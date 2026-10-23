"""
dml/diagnostics.py
------------------
Pre- and post-estimation diagnostics for the DML causal pipeline.

Runs before nuisance fitting to verify that causal identification
assumptions are plausible, and after estimation to check residual
quality. Three assumption classes are checked:

    OVERLAP (positivity)
        Every unit must have a non-zero probability of receiving each
        treatment level. Violations mean some grid cells are always
        treated or always untreated — causal effects are not identified
        there. Diagnosed via propensity score distribution and
        min/max treatment probability checks.

    BALANCE
        Confounders X should be balanced across treatment groups after
        conditioning. Diagnosed via standardised mean differences (SMD)
        between treated and control groups. SMD > 0.1 flags imbalance.

    RESIDUAL QUALITY
        After nuisance fitting, residuals should be approximately
        uncorrelated with X (the orthogonality condition of DML).
        Diagnosed via partial correlations of residuals with each
        confounder column.

All checks produce a structured report and a summary pass/warn/fail
flag per assumption. The pipeline should not proceed to estimation
if critical failures are detected.

Usage:
    from dml.diagnostics import run_all_diagnostics

    report = run_all_diagnostics(data, residuals)
    report.print_summary()
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import label_binarize
from scipy import stats


# ---------------------------------------------------------------------------
# Report dataclass
# ---------------------------------------------------------------------------

@dataclass
class DiagnosticsReport:
    """Container for all diagnostic results."""

    overlap_flags   : dict = field(default_factory=dict)
    balance_flags   : dict = field(default_factory=dict)
    residual_flags  : dict = field(default_factory=dict)
    overlap_df      : pd.DataFrame = None
    balance_df      : pd.DataFrame = None
    residual_df     : pd.DataFrame = None

    def print_summary(self):
        print("\n" + "="*60)
        print("  Diagnostics Summary")
        print("="*60)

        print("\n  Overlap (positivity):")
        for treatment, flag in self.overlap_flags.items():
            status = ("PASS" if flag == "pass" else
                       "WARN" if flag == "warn" else
                       "N/A (no variance)" if flag == "no_variance" else
                       "FAIL")
            print(f"    {treatment:30s} {status}")

        print("\n  Balance (SMD):")
        for treatment, flag in self.balance_flags.items():
            status = "PASS" if flag == "pass" else ("WARN" if flag == "warn" else "FAIL")
            print(f"    {treatment:30s} {status}")

        print("\n  Residual orthogonality:")
        for var, flag in self.residual_flags.items():
            status = "PASS" if flag == "pass" else ("WARN" if flag == "warn" else "FAIL")
            print(f"    {var:30s} {status}")

        all_flags = {**self.overlap_flags,
                      **self.balance_flags,
                      **self.residual_flags}.values()
        n_fail = sum(1 for f in all_flags if f == "fail")
        n_warn = sum(1 for f in all_flags if f == "warn")
        n_na   = sum(1 for f in all_flags if f == "no_variance")

        print(f"\n  Total: {n_fail} FAIL  {n_warn} WARN  {n_na} N/A (no variance)")
        if n_fail > 0:
            print("  Action required: address FAIL items before proceeding.")
        elif n_warn > 0:
            print("  Proceed with caution — review WARN items.")
        else:
            print("  All checks passed.")
        print("="*60)


# ---------------------------------------------------------------------------
# Overlap diagnostics
# ---------------------------------------------------------------------------

def _check_overlap_continuous(T_col, X, treatment_name, verbose):
    """
    For continuous treatments: check overlap via propensity score
    estimated by a gradient boosting regressor.

    Overlap is assessed by the distribution of predicted propensity
    scores — extreme values near 0 or 1 indicate positivity violations.
    """
    prop = cross_val_predict(
        GradientBoostingRegressor(n_estimators=100, random_state=42),
        X.values, T_col.values,
        cv=5, method="predict",
    )
    prop_clipped = np.clip(prop, 0, 1)

    frac_extreme = np.mean((prop_clipped < 0.05) | (prop_clipped > 0.95))

    if verbose:
        print(f"  [{treatment_name}] propensity range: "
              f"[{prop_clipped.min():.3f}, {prop_clipped.max():.3f}]  "
              f"extreme fraction: {frac_extreme:.3f}")

    flag = "pass" if frac_extreme < 0.05 else \
           "warn" if frac_extreme < 0.20 else "fail"

    return prop_clipped, frac_extreme, flag


def _check_overlap_binary(T_col, X, treatment_name, verbose):
    """
    For binary treatments: check overlap via logistic regression
    propensity scores. Extreme scores indicate near-deterministic
    treatment assignment — a positivity violation.

    If the treatment has only one observed class (e.g. a proxy that
    never fires in a given AOI, such as cover_crop_proxy in a
    non-irrigated mountain region), overlap is undefined rather than
    failing: there is no variation to assess positivity against. This
    is reported as a structural "no_variance" flag instead of crashing,
    keeping the pipeline robust across heterogeneous AOIs.
    """
    n_classes = T_col.nunique()

    if n_classes < 2:
        only_value = T_col.iloc[0] if len(T_col) else float("nan")
        if verbose:
            print(f"  [{treatment_name}] SKIPPED: only one class present "
                  f"(value={only_value}). Overlap undefined; treatment has "
                  f"no variance in this AOI.")
        # Return a degenerate but well-formed result so downstream
        # reporting code does not need special-casing.
        prop = np.full(len(T_col), float(only_value))
        return prop, float("nan"), "no_variance"

    prop = cross_val_predict(
        LogisticRegressionCV(cv=5, max_iter=1000, random_state=42),
        X.values, T_col.values.astype(int),
        cv=5, method="predict_proba",
    )[:, 1]

    frac_extreme = np.mean((prop < 0.05) | (prop > 0.95))

    if verbose:
        print(f"  [{treatment_name}] propensity range: "
              f"[{prop.min():.3f}, {prop.max():.3f}]  "
              f"extreme fraction: {frac_extreme:.3f}")

    flag = "pass" if frac_extreme < 0.05 else \
           "warn" if frac_extreme < 0.20 else "fail"

    return prop, frac_extreme, flag


def check_overlap(data, verbose=True):
    """
    Check overlap (positivity) for all treatments.

    Parameters
    ----------
    data : ParcelData
    verbose : bool

    Returns
    -------
    pd.DataFrame
        One row per treatment with columns:
        treatment, prop_min, prop_max, frac_extreme, flag.
    dict
        {treatment: flag} for report.
    """
    if verbose:
        print("\n[diagnostics] Checking overlap...")

    rows  = []
    flags = {}

    binary_treatments = ["cover_crop_proxy"]

    for treatment in data.T.columns:
        T_col = data.T[treatment].dropna()
        X_sub = data.X.loc[T_col.index]

        if treatment in binary_treatments:
            prop, frac_extreme, flag = _check_overlap_binary(
                T_col, X_sub, treatment, verbose)
        else:
            prop, frac_extreme, flag = _check_overlap_continuous(
                T_col, X_sub, treatment, verbose)

        rows.append({
            "treatment"    : treatment,
            "prop_min"     : round(float(prop.min()), 4),
            "prop_max"     : round(float(prop.max()), 4),
            "frac_extreme" : round(float(frac_extreme), 4),
            "flag"         : flag,
        })
        flags[treatment] = flag

    df = pd.DataFrame(rows)
    return df, flags


# ---------------------------------------------------------------------------
# Balance diagnostics
# ---------------------------------------------------------------------------

def _standardised_mean_diff(X, T_binary):
    """
    Compute standardised mean difference (SMD) for each column of X
    between treated (T=1) and control (T=0) groups.

    SMD = (mean_treated - mean_control) / pooled_std

    |SMD| < 0.1  → good balance
    |SMD| 0.1–0.2 → mild imbalance (warn)
    |SMD| > 0.2  → substantial imbalance (fail)
    """
    treated = X[T_binary == 1]
    control = X[T_binary == 0]

    mean_diff = treated.mean() - control.mean()
    pooled_sd = np.sqrt(
        (treated.std() ** 2 + control.std() ** 2) / 2
    ).replace(0, np.nan)

    smd = (mean_diff / pooled_sd).abs()
    return smd


def check_balance(data, verbose=True):
    """
    Check covariate balance between treated and control groups
    for all binary and discretised treatments.

    For continuous treatments, binarises at the median.

    Parameters
    ----------
    data : ParcelData
    verbose : bool

    Returns
    -------
    pd.DataFrame
        SMD per treatment × confounder.
    dict
        {treatment: flag}.
    """
    if verbose:
        print("\n[diagnostics] Checking covariate balance...")

    all_smd = {}
    flags   = {}

    for treatment in data.T.columns:
        T_col   = data.T[treatment].dropna()
        X_sub   = data.X.loc[T_col.index]

        # Binarise continuous treatments at median for SMD computation
        T_binary = (T_col >= T_col.median()).astype(int)

        smd = _standardised_mean_diff(X_sub, T_binary)
        all_smd[treatment] = smd

        max_smd = smd.max()
        flag = "pass" if max_smd < 0.1 else \
               "warn" if max_smd < 0.2 else "fail"
        flags[treatment] = flag

        if verbose:
            n_imbalanced = (smd > 0.1).sum()
            print(f"  [{treatment}] max SMD={max_smd:.3f}  "
                  f"covariates with |SMD|>0.1: {n_imbalanced}  [{flag}]")

    balance_df = pd.DataFrame(all_smd).T
    balance_df.index.name = "treatment"

    return balance_df, flags


# ---------------------------------------------------------------------------
# Residual orthogonality diagnostics
# ---------------------------------------------------------------------------

def check_residual_orthogonality(data, residuals, verbose=True):
    """
    Check that nuisance residuals are approximately uncorrelated with
    confounders X — the Neyman orthogonality condition of DML.

    For each residual column, computes Spearman correlation with each
    confounder and flags variables with |correlation| > 0.1.

    Parameters
    ----------
    data : ParcelData
    residuals : Residuals  (output of nuisance.fit_nuisance_models)
    verbose : bool

    Returns
    -------
    pd.DataFrame
        Max |Spearman correlation| per residual column.
    dict
        {residual_col: flag}.
    """
    if verbose:
        print("\n[diagnostics] Checking residual orthogonality...")

    all_res = pd.concat([residuals.Y_res, residuals.T_res], axis=1)
    rows    = []
    flags   = {}

    for col in all_res.columns:
        res = all_res[col].dropna()
        X_sub = data.X.loc[res.index]

        corrs = X_sub.apply(
            lambda x: stats.spearmanr(
                res.values, x.values, nan_policy="omit"
            ).statistic
        )
        max_corr = corrs.abs().max()
        top_var  = corrs.abs().idxmax()

        flag = "pass" if max_corr < 0.1 else \
               "warn" if max_corr < 0.2 else "fail"
        flags[col] = flag

        rows.append({
            "residual"     : col,
            "max_abs_corr" : round(float(max_corr), 4),
            "top_covariate": top_var,
            "flag"         : flag,
        })

        if verbose:
            print(f"  [{col}] max |corr|={max_corr:.3f}  "
                  f"top covariate: {top_var}  [{flag}]")

    df = pd.DataFrame(rows)
    return df, flags


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_all_diagnostics(data, residuals=None, verbose=True):
    """
    Run all diagnostics and return a structured report.

    Parameters
    ----------
    data : ParcelData
    residuals : Residuals, optional
        If provided, residual orthogonality checks are included.
        Pass None to run overlap and balance only (pre-estimation).
    verbose : bool

    Returns
    -------
    DiagnosticsReport
    """
    report = DiagnosticsReport()

    overlap_df, overlap_flags       = check_overlap(data, verbose)
    balance_df, balance_flags       = check_balance(data, verbose)

    report.overlap_df    = overlap_df
    report.balance_df    = balance_df
    report.overlap_flags = overlap_flags
    report.balance_flags = balance_flags

    if residuals is not None:
        resid_df, resid_flags          = check_residual_orthogonality(
                                            data, residuals, verbose)
        report.residual_df    = resid_df
        report.residual_flags = resid_flags

    report.print_summary()
    return report


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    from dml.data     import load_parcel_data
    from dml.nuisance import fit_nuisance_models

    if len(sys.argv) < 2:
        print("Usage: python -m dml.diagnostics <path_to_parcel_csv>")
        sys.exit(1)

    data      = load_parcel_data(sys.argv[1], verbose=False)
    residuals = fit_nuisance_models(data, learner="rf", verbose=False)

    report = run_all_diagnostics(data, residuals, verbose=True)


# ---------------------------------------------------------------------------
# Treatment-outcome circularity
# ---------------------------------------------------------------------------

def check_circularity(data, verbose=True, warn_at=0.30, fail_at=0.60):
    """
    Quantify shared-basis circularity between each treatment proxy and each
    outcome.

    Several proxies are built from the same optical indices as the outcomes.
    In particular fertilisation_proxy contains peak-season NDVI while the
    peak_evi outcome is peak-season EVI over the same window, so the two
    share an optical basis by construction. This check reports the
    correlation per AOI so the strength of the overlap is known for every
    region.

    A high correlation does not by itself invalidate an estimate: DML
    orthogonalises against the confounders, not against the outcome. It does
    mean the effect must be read as a scoped association.

    Returns
    -------
    pd.DataFrame with columns:
        treatment, outcome, pearson_r, abs_r, flag
    """
    if verbose:
        print("\n[diagnostics] Checking treatment-outcome circularity...")

    rows = []
    for t in data.T.columns:
        tv = pd.to_numeric(data.T[t], errors="coerce").values
        for o in data.Y.columns:
            ov = pd.to_numeric(data.Y[o], errors="coerce").values
            m = np.isfinite(tv) & np.isfinite(ov)
            if m.sum() < 10 or np.nanstd(tv[m]) < 1e-12 or np.nanstd(ov[m]) < 1e-12:
                r, flag = np.nan, "n/a"
            else:
                r = float(np.corrcoef(tv[m], ov[m])[0, 1])
                a = abs(r)
                flag = "fail" if a >= fail_at else "warn" if a >= warn_at else "pass"
            rows.append({
                "treatment": t, "outcome": o,
                "pearson_r": None if not np.isfinite(r) else round(r, 4),
                "abs_r"    : None if not np.isfinite(r) else round(abs(r), 4),
                "flag"     : flag,
            })
            if verbose and flag in ("warn", "fail"):
                print(f"  [{t} vs {o}] r={r:+.3f}  [{flag}] "
                      f"shared optical basis likely")

    df = pd.DataFrame(rows)
    if verbose:
        n_fail = int((df["flag"] == "fail").sum())
        n_warn = int((df["flag"] == "warn").sum())
        print(f"  Circularity: {n_fail} fail, {n_warn} warn "
              f"(|r| >= {fail_at} fail, >= {warn_at} warn)")
    return df
