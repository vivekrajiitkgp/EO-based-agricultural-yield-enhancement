"""
dml/estimator.py
----------------
Second-stage causal effect estimation for the Double/Debiased ML pipeline.

Takes the out-of-fold residuals from nuisance.py and estimates:

    ATE  — Average Treatment Effect
           single number: average causal effect of treatment across all
           grid cells in the AOI

    CATE — Conditional Average Treatment Effect
           one value per grid cell: how the treatment effect varies
           with local conditions (soil, phenology, climate)

Two estimators are used, as specified in the proposal:

    LinearDML  — for ATE and linear heterogeneity in X
                 Uses the Frisch-Waugh-Lovell projection:
                 (Y - m̂(X)) ~ θ(X) · (T - ê(X))
                 Pointwise-consistent, asymptotically normal.

    CausalForestDML — for non-linear CATE
                      Honest causal forest (Wager & Athey 2018)
                      with infinitesimal jackknife confidence intervals.
                      Captures complex heterogeneity in treatment response
                      across different agro-ecological zones.

All five treatments are estimated in parallel against all three outcomes,
producing a treatment × outcome matrix of ATE/CATE estimates.

Usage:
    from dml.estimator import fit_all_effects

    effects = fit_all_effects(data, residuals)
    print(effects.ate_table)
"""

import numpy as np
import pandas as pd
from collections import namedtuple

from econml.dml import LinearDML, CausalForestDML
from sklearn.linear_model import ElasticNetCV
from sklearn.ensemble import RandomForestRegressor


# ---------------------------------------------------------------------------
# Named tuples for results
# ---------------------------------------------------------------------------

ATEResult = namedtuple("ATEResult", [
    "treatment", "outcome",
    "ate", "ate_se", "ate_ci_low", "ate_ci_high",
    "pvalue",
])

CATEResult = namedtuple("CATEResult", [
    "treatment", "outcome",
    "cate",          # pd.Series — one value per grid cell
    "cate_ci_low",
    "cate_ci_high",
    "estimator",     # fitted CausalForestDML object (for further inspection)
])

EffectsBundle = namedtuple("EffectsBundle", [
    "ate_table",     # pd.DataFrame — summary of all ATE estimates
    "cate_results",  # list of CATEResult
    "ate_results",   # list of ATEResult
])


# ---------------------------------------------------------------------------
# Second-stage nuisance handling
# ---------------------------------------------------------------------------
# The inputs to LinearDML / CausalForestDML below are ALREADY out-of-fold
# residuals from the spatially blocked cross-fitting in dml/nuisance.py.
#
# "insample" (default, used for the Paphos analysis): EconML refits
#   model_y/model_t on the residuals in-sample (cv=1) and residualises a
#   second time: ElasticNet (linear in X) for the ATE, a random forest on
#   [X, coordinates] for the CATE. For the ATE this is an additional linear
#   partialling-out of X.
# "identity": zero-prediction nuisance models, so the cross-fitted residuals
#   enter the final stage unchanged. Use it as a sensitivity check.
#
# Select with run_dml.py --second-stage, or AGRI_SECOND_STAGE=insample|identity.
import os as _os
SECOND_STAGE = _os.environ.get("AGRI_SECOND_STAGE", "insample").strip().lower()


def _check_second_stage():
    if SECOND_STAGE not in ("insample", "identity"):
        raise ValueError(f"SECOND_STAGE must be 'insample' or 'identity', got {SECOND_STAGE!r}")
    return SECOND_STAGE


def _zero_model():
    """Nuisance model that predicts 0: residuals pass through unchanged."""
    from sklearn.dummy import DummyRegressor
    return DummyRegressor(strategy="constant", constant=0.0)


# ---------------------------------------------------------------------------
# Model constructors (final-stage models)
# ---------------------------------------------------------------------------

def _final_model():
    """
    Final-stage model for LinearDML heterogeneity.
    ElasticNet is used because the second stage is low-dimensional
    (residuals regressed on residuals × X features).
    """
    return ElasticNetCV(
        l1_ratio=[0.1, 0.5, 0.9, 1.0],
        cv=5,
        max_iter=2000,
        random_state=42,
    )


def _forest_model():
    """Nuisance model for CausalForestDML internal re-fitting."""
    return RandomForestRegressor(
        n_estimators=200,
        max_features="sqrt",
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=42,
    )


# ---------------------------------------------------------------------------
# ATE estimation via LinearDML
# ---------------------------------------------------------------------------

def _estimate_ate(Y_res, T_res, X, treatment, outcome, verbose):
    """
    Estimate ATE for one treatment-outcome pair using LinearDML.

    LinearDML fits:
        Y_res ~ θ · T_res + θ_het(X) · T_res

    The ATE is the coefficient θ (constant part).
    Standard errors are analytic (sandwich estimator).

    Parameters
    ----------
    Y_res : pd.Series   outcome residuals
    T_res : pd.Series   treatment residuals
    X : pd.DataFrame    confounder matrix (used for heterogeneity)
    treatment : str
    outcome : str
    verbose : bool

    Returns
    -------
    ATEResult
    """
    y = Y_res.values.reshape(-1, 1)
    t = T_res.values.reshape(-1, 1)
    x = X.values

    # Remove rows with any NaN (can occur in thin folds)
    mask = (~np.isnan(y.ravel()) & ~np.isnan(t.ravel()) &
            ~np.any(np.isnan(x), axis=1))
    y, t, x = y[mask], t[mask], x[mask]

    # Guard against degenerate treatment residuals. When the treatment
    # proxy has near-zero variance across the whole AOI (e.g. a proxy
    # that never fires, or one whose nuisance model perfectly absorbs
    # all variance because the raw proxy is itself constant), T_res is
    # all zero or numerically negligible. econml's LinearDML.fit()
    # internally calls dml_sensitivity_values(), which inverts a
    # variance matrix built from T_res; with zero treatment residual
    # variance that matrix is exactly singular and numpy raises
    # LinAlgError: Singular matrix, crashing the whole run.
    #
    # A treatment with no residual variance has, by construction, no
    # identifiable causal effect: there is nothing left in T after
    # removing what X already explains, so theta cannot be estimated.
    # The result is reported as not identified (NaN), not as a zero effect.
    t_res_std = float(np.std(t)) if len(t) else 0.0
    if t_res_std < 1e-8:
        if verbose:
            print(f"    [{treatment} -> {outcome}] SKIPPED: treatment residual "
                  f"has no variance (std={t_res_std:.2e}). ATE is not "
                  f"identifiable for this pair in this AOI.")
        return ATEResult(
            treatment=treatment, outcome=outcome,
            ate=float("nan"), ate_se=float("nan"),
            ate_ci_low=float("nan"), ate_ci_high=float("nan"),
            pvalue=float("nan"),
        )

    insample = _check_second_stage() == "insample"
    est = LinearDML(
        model_y=_final_model() if insample else _zero_model(),
        model_t=_final_model() if insample else _zero_model(),
        discrete_treatment=False,
        cv=1,                   # residuals already cross-fitted upstream
        random_state=42,
    )

    # y and t are out-of-fold residuals. "insample": EconML partials X out of
    # them once more with ElasticNet; "identity": they pass unchanged. The
    # final stage regresses on T_res (x) [1, X]; the ATE is the sample mean of
    # theta(X). See the SECOND_STAGE note at the top of this module.
    est.fit(y, t, X=x)

    inference = est.ate_inference(X=x)

    # PopulationSummaryResults — use summary_frame() which is stable across
    # EconML versions. Column names vary slightly so we try common variants.
    try:
        summary = inference.summary_frame()
        # Try standard column names first
        col_map = {
            "point_estimate": ["point_estimate", "mean", "ATE"],
            "stderr":         ["stderr", "std_err", "se"],
            "ci_lower":       ["ci_lower", "lower", "ci_lower_bound"],
            "ci_upper":       ["ci_upper", "upper", "ci_upper_bound"],
            "pvalue":         ["pvalue", "p_value", "P>|z|", "pval"],
        }
        def _get_col(df, candidates):
            for c in candidates:
                if c in df.columns:
                    return float(df[c].iloc[0])
            # last resort: positional
            return float(df.iloc[0, candidates.index(candidates[0])])

        ate     = _get_col(summary, col_map["point_estimate"])
        ate_se  = _get_col(summary, col_map["stderr"])
        ci_low  = _get_col(summary, col_map["ci_lower"])
        ci_high = _get_col(summary, col_map["ci_upper"])
        pval    = _get_col(summary, col_map["pvalue"])

    except Exception:
        # EconML versions without summary_frame(): use the raw attributes
        ate     = float(np.asarray(inference.mean_point).ravel()[0])
        ate_se  = float(np.asarray(inference.stderr_mean).ravel()[0])
        ci      = inference.conf_int_mean()
        ci_low  = float(np.asarray(ci[0]).ravel()[0])
        ci_high = float(np.asarray(ci[1]).ravel()[0])
        # Reconstruct p-value from z-statistic: p = 2*(1 - Φ(|z|))
        from scipy import stats as _stats
        z    = ate / ate_se if ate_se > 0 else 0.0
        pval = float(2 * (1 - _stats.norm.cdf(abs(z))))

    if verbose:
        print(f"    ATE [{treatment} → {outcome}]: "
              f"{ate:+.4f}  SE={ate_se:.4f}  "
              f"95%CI=[{ci_low:.4f}, {ci_high:.4f}]  p={pval:.3f}")

    return ATEResult(
        treatment=treatment, outcome=outcome,
        ate=ate, ate_se=ate_se,
        ate_ci_low=ci_low, ate_ci_high=ci_high,
        pvalue=pval,
    )


# ---------------------------------------------------------------------------
# CATE estimation via CausalForestDML
# ---------------------------------------------------------------------------

def _estimate_cate(Y_res, T_res, X, coords, treatment, outcome, verbose):
    """
    Estimate CATE for one treatment-outcome pair using CausalForestDML.

    CausalForestDML fits an honest causal forest on the residuals,
    producing a CATE estimate per grid cell with confidence intervals
    derived from the infinitesimal jackknife (Wager et al. 2014).

    Spatial coordinates are appended to X so the forest can capture
    spatially varying heterogeneity — a key requirement for producing
    interpretable effect maps.

    Parameters
    ----------
    Y_res : pd.Series
    T_res : pd.Series
    X : pd.DataFrame
    coords : pd.DataFrame  longitude, latitude
    treatment : str
    outcome : str
    verbose : bool

    Returns
    -------
    CATEResult
    """
    y = Y_res.values.reshape(-1, 1)
    t = T_res.values.reshape(-1, 1)

    # Append coordinates to X for spatial heterogeneity
    X_aug = np.hstack([X.values, coords.values])

    mask = (~np.isnan(y.ravel()) & ~np.isnan(t.ravel()) &
            ~np.any(np.isnan(X_aug), axis=1))
    y, t, X_aug_fit = y[mask], t[mask], X_aug[mask]
    index_fit = X.index[mask]

    # Same degenerate-residual guard as _estimate_ate. CausalForestDML's
    # honest splitting and infinitesimal jackknife inference both assume
    # genuine treatment variance; with a constant T_res the forest has
    # nothing to split on and downstream variance estimation is
    # undefined. Return an all-NaN CATE surface rather than crashing or
    # producing a meaningless all-zero map.
    t_res_std = float(np.std(t)) if len(t) else 0.0
    if t_res_std < 1e-8:
        if verbose:
            print(f"    [{treatment} -> {outcome}] CATE SKIPPED: treatment "
                  f"residual has no variance (std={t_res_std:.2e}).")
        nan_series = pd.Series(np.nan, index=index_fit, name=f"cate_{treatment}_{outcome}")
        return CATEResult(
            treatment=treatment, outcome=outcome,
            cate=nan_series,
            cate_ci_low=nan_series.rename(f"cate_ci_low_{treatment}_{outcome}"),
            cate_ci_high=nan_series.rename(f"cate_ci_high_{treatment}_{outcome}"),
            estimator=None,
        )

    insample = _check_second_stage() == "insample"
    est = CausalForestDML(
        model_y=_forest_model() if insample else _zero_model(),
        model_t=_forest_model() if insample else _zero_model(),
        n_estimators=500,
        min_samples_leaf=10,
        max_depth=None,
        honest=True,           # honest splitting — reduces overfitting bias
        inference=True,        # enables infinitesimal jackknife CIs
        cv=1,                  # residuals pre-computed
        random_state=42,
        n_jobs=-1,
    )

    est.fit(y, t, X=X_aug_fit)

    cate_pred = est.effect(X_aug_fit)
    cate_ci   = est.effect_interval(X_aug_fit, alpha=0.05)

    cate     = pd.Series(cate_pred.ravel(),    index=index_fit, name=f"cate_{treatment}_{outcome}")
    ci_low   = pd.Series(cate_ci[0].ravel(),   index=index_fit, name=f"cate_ci_low_{treatment}_{outcome}")
    ci_high  = pd.Series(cate_ci[1].ravel(),   index=index_fit, name=f"cate_ci_high_{treatment}_{outcome}")

    if verbose:
        print(f"    CATE [{treatment} → {outcome}]: "
              f"mean={cate.mean():+.4f}  "
              f"std={cate.std():.4f}  "
              f"[{cate.min():.4f}, {cate.max():.4f}]")

    return CATEResult(
        treatment=treatment, outcome=outcome,
        cate=cate, cate_ci_low=ci_low, cate_ci_high=ci_high,
        estimator=est,
    )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def fit_all_effects(
    data,
    residuals,
    estimate_cate=True,
    verbose=True,
):
    """
    Estimate ATE and CATE for all treatment-outcome pairs.

    Parameters
    ----------
    data : ParcelData
        Output of dml.data.load_parcel_data().
    residuals : Residuals
        Output of dml.nuisance.fit_nuisance_models().
    estimate_cate : bool
        If True, fits CausalForestDML for CATE in addition to ATE.
        Set False for a fast ATE-only run. Default True.
    verbose : bool
        Print per-pair summaries. Default True.

    Returns
    -------
    EffectsBundle
        Named tuple with ate_table (pd.DataFrame), ate_results (list),
        cate_results (list).
    """
    ate_results  = []
    cate_results = []

    treatments = data.T.columns.tolist()
    outcomes   = data.Y.columns.tolist()

    for treatment in treatments:
        for outcome in outcomes:

            if verbose:
                print(f"\n[estimator] {treatment} → {outcome}")

            Y_res = residuals.Y_res[outcome]
            T_res = residuals.T_res[treatment]

            # --- ATE ---
            ate_result = _estimate_ate(
                Y_res, T_res, data.X,
                treatment, outcome, verbose,
            )
            ate_results.append(ate_result)

            # --- CATE ---
            if estimate_cate:
                cate_result = _estimate_cate(
                    Y_res, T_res, data.X, data.coords,
                    treatment, outcome, verbose,
                )
                cate_results.append(cate_result)

    # --- ATE summary table ---
    ate_table = pd.DataFrame([
        {
            "treatment"  : r.treatment,
            "outcome"    : r.outcome,
            "ATE"        : round(r.ate, 4),
            "SE"         : round(r.ate_se, 4),
            "CI_low"     : round(r.ate_ci_low, 4),
            "CI_high"    : round(r.ate_ci_high, 4),
            "p_value"    : round(r.pvalue, 4),
            "significant": r.pvalue < 0.05,
        }
        for r in ate_results
    ])

    print("\n[estimator] ATE summary:")
    print(ate_table.to_string(index=False))

    return EffectsBundle(
        ate_table=ate_table,
        ate_results=ate_results,
        cate_results=cate_results,
    )


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    from dml.data      import load_parcel_data
    from dml.nuisance  import fit_nuisance_models

    if len(sys.argv) < 2:
        print("Usage: python -m dml.estimator <path_to_parcel_csv>")
        sys.exit(1)

    data      = load_parcel_data(sys.argv[1], verbose=True)
    residuals = fit_nuisance_models(data, learner="rf", verbose=False)

    print("\nEstimating causal effects...")
    effects = fit_all_effects(data, residuals, estimate_cate=True, verbose=True)

    print("\nFull ATE table:")
    print(effects.ate_table.to_string(index=False))
