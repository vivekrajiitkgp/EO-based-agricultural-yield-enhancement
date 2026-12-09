"""
dml/refutation.py
-----------------
Refutation tests and sensitivity analysis for the DML causal pipeline.

Four perturbation/sensitivity diagnostics are available.
Passing them does not establish causal identification:

    1. PLACEBO TREATMENT
       Replace the real treatment with a randomly permuted version.
       ATE on the permuted treatment should be near zero.

    2. RANDOM CONFOUNDER
       Add a randomly generated covariate to X and re-estimate.
       ATE should not change materially (threshold: 10%/25%).

    3. SUBSET STABILITY
       Re-estimate ATE on random 80% subsets and check stability.
       Coefficient of variation threshold: 0.25 (pass) / 0.50 (warn).

    4. SENSITIVITY BOUNDS (unobserved confounding)
       E-value framework (VanderWeele & Ding 2017): minimum confounder
       strength needed to explain away the observed effect.
       E-value > 2: robust; 1.5-2: moderate; < 1.5: fragile.

Placebo and subset loops are parallelised with joblib for speed on
multi-core machines. The random confounder test requires a single
re-run and is not parallelised.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from joblib import Parallel, delayed

from dml.nuisance  import fit_nuisance_models
from dml.estimator_legacy import fit_all_effects


# ---------------------------------------------------------------------------
# Report dataclass
# ---------------------------------------------------------------------------

@dataclass
class RefutationReport:
    placebo_df  : pd.DataFrame = None
    random_df   : pd.DataFrame = None
    subset_df   : pd.DataFrame = None
    evalue_df   : pd.DataFrame = None

    def print_summary(self):
        print("\n" + "="*65)
        print("  Refutation Report")
        print("="*65)

        if self.placebo_df is not None and not self.placebo_df.empty:
            print("\n  1. Placebo treatment test")
            print("     (ATE on permuted treatment -- should be ~0)")
            print(self.placebo_df[
                ["treatment","outcome","placebo_ate_mean",
                 "placebo_ate_std","flag"]
            ].to_string(index=False))

        if self.random_df is not None and not self.random_df.empty:
            print("\n  2. Random confounder test")
            print("     (ATE change after adding random X -- should be <10%)")
            print(self.random_df[
                ["treatment","outcome","original_ate",
                 "new_ate","pct_change","flag"]
            ].to_string(index=False))

        if self.subset_df is not None and not self.subset_df.empty:
            print("\n  3. Subset stability test")
            print("     (ATE std across 80% subsets -- should be <50% of ATE)")
            print(self.subset_df[
                ["treatment","outcome","subset_ate_mean",
                 "subset_ate_std","cv","flag"]
            ].to_string(index=False))

        if self.evalue_df is not None and not self.evalue_df.empty:
            print("\n  4. E-value sensitivity bounds")
            print("     (min confounder strength to explain away effect)")
            print(self.evalue_df[
                ["treatment","outcome","ate","evalue",
                 "evalue_ci","interpretation"]
            ].to_string(index=False))

        print("="*65)


# ---------------------------------------------------------------------------
# Parallel worker for one placebo permutation
# ---------------------------------------------------------------------------

def _run_one_placebo(seed, data, learner, n_rows, n_cols):
    """Fit nuisance models and estimate ATE for one shuffled treatment."""
    rng   = np.random.default_rng(seed)
    T_perm = data.T.copy()
    for col in T_perm.columns:
        T_perm[col] = rng.permutation(T_perm[col].values)

    from dml.data_legacy import ParcelData
    data_perm = ParcelData(
        X=data.X, T=T_perm, Y=data.Y,
        coords=data.coords, meta=data.meta, df_raw=data.df_raw,
    )
    try:
        res     = fit_nuisance_models(data_perm, learner=learner, n_rows=n_rows, n_cols=n_cols, n_jobs=1, verbose=False)
        effects = fit_all_effects(data_perm, res, estimate_cate=False, verbose=False)
        return {(r["treatment"], r["outcome"]): r["ATE"]
                for _, r in effects.ate_table.iterrows()}
    except Exception:
        return {}


def placebo_test(data, n_permutations=50, learner="rf", verbose=True,
                 n_jobs=-1, n_rows=4, n_cols=6, effects=None):
    """
    Permutation-based placebo test, parallelised across permutations.

    Parameters
    ----------
    n_jobs : int
        Parallel workers. -1 uses all cores.
    """
    if verbose:
        print(f"\n[refutation] Placebo test "
              f"({n_permutations} permutations, parallel) ...")

    seeds = list(range(n_permutations))

    results = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(_run_one_placebo)(seed, data, learner, n_rows, n_cols) for seed in seeds
    )

    placebo_ates = {(t, o): [] for t in data.T.columns for o in data.Y.columns}
    for result in results:
        for key, ate in result.items():
            if key in placebo_ates:
                placebo_ates[key].append(ate)

    rows = []
    for (treatment, outcome), ates in placebo_ates.items():
        if not ates:
            continue
        ates_arr = np.array(ates)
        mean_ate = float(np.mean(ates_arr))
        std_ate  = float(np.std(ates_arr))
        flag = ("pass" if abs(mean_ate) < 2 * std_ate else
                "warn" if abs(mean_ate) < 4 * std_ate else "fail")
        # Additional diagnostic (does not change `flag`): where the real ATE sits
        # in the permutation distribution. The flag rule above only checks
        # that permuted effects centre on zero; it never uses the real ATE.
        real_ate, perm_p = np.nan, np.nan
        if effects is not None:
            tab = effects.ate_table.set_index(["treatment", "outcome"])
            if (treatment, outcome) in tab.index:
                real_ate = float(tab.loc[(treatment, outcome), "ATE"])
                perm_p = float((1 + np.sum(np.abs(ates_arr) >= abs(real_ate)))
                               / (1 + len(ates_arr)))
        rows.append({
            "treatment"       : treatment,
            "outcome"         : outcome,
            "placebo_ate_mean": round(mean_ate, 4),
            "placebo_ate_std" : round(std_ate, 4),
            "n_permutations"  : len(ates),
            "learner"         : learner,
            "real_ate"        : round(real_ate, 4) if np.isfinite(real_ate) else np.nan,
            "perm_pvalue"     : round(perm_p, 4) if np.isfinite(perm_p) else np.nan,
            "flag"            : flag,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Random confounder test (single run, not parallelised)
# ---------------------------------------------------------------------------

def random_confounder_test(data, residuals, effects, verbose=True, learner="rf", n_rows=4, n_cols=6):
    """
    Add one random noise column to X and re-estimate ATE.
    ATE change > 10%: warn; > 25%: fail.
    """
    if verbose:
        print("\n[refutation] Random confounder test...")

    rng   = np.random.default_rng(123)
    X_aug = data.X.copy()
    X_aug["random_noise"] = rng.standard_normal(len(X_aug))

    from dml.data_legacy import ParcelData
    data_aug = ParcelData(
        X=X_aug, T=data.T, Y=data.Y,
        coords=data.coords, meta=data.meta, df_raw=data.df_raw,
    )

    res_aug     = fit_nuisance_models(data_aug, learner=learner, n_rows=n_rows, n_cols=n_cols, n_jobs=1, verbose=False)
    effects_aug = fit_all_effects(data_aug, res_aug,
                                  estimate_cate=False, verbose=False)

    orig_table = effects.ate_table.set_index(["treatment", "outcome"])
    new_table  = effects_aug.ate_table.set_index(["treatment", "outcome"])

    rows = []
    for idx in orig_table.index:
        orig_ate   = orig_table.loc[idx, "ATE"]
        new_ate    = new_table.loc[idx, "ATE"] if idx in new_table.index else np.nan
        pct_change = abs(new_ate - orig_ate) / (abs(orig_ate) + 1e-8) * 100
        flag = ("pass" if pct_change < 10 else
                "warn" if pct_change < 25 else "fail")
        rows.append({
            "treatment"   : idx[0],
            "outcome"     : idx[1],
            "original_ate": round(float(orig_ate), 4),
            "new_ate"     : round(float(new_ate), 4),
            "pct_change"  : round(float(pct_change), 2),
            "learner"     : learner,
            "flag"        : flag,
        })
        if verbose:
            print(f"  [{idx[0]} → {idx[1]}] "
                  f"orig={orig_ate:+.4f}  new={new_ate:+.4f}  "
                  f"delta={pct_change:.1f}%  [{flag}]")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Parallel worker for one subset stability iteration
# ---------------------------------------------------------------------------

def _run_one_subset(seed, data, subset_frac, learner, n_rows, n_cols):
    """Fit and estimate ATE on one random subset."""
    rng = np.random.default_rng(seed)
    n   = len(data.X)
    idx = sorted(rng.choice(n, size=int(n * subset_frac), replace=False))

    from dml.data_legacy import ParcelData
    data_sub = ParcelData(
        X      = data.X.iloc[idx],
        T      = data.T.iloc[idx],
        Y      = data.Y.iloc[idx],
        coords = data.coords.iloc[idx],
        meta   = data.meta.iloc[idx] if len(data.meta) > 0 else data.meta,
        df_raw = data.df_raw,
    )
    try:
        res     = fit_nuisance_models(data_sub, learner=learner, n_rows=n_rows, n_cols=n_cols, n_jobs=1, verbose=False)
        effects = fit_all_effects(data_sub, res, estimate_cate=False, verbose=False)
        return {(r["treatment"], r["outcome"]): r["ATE"]
                for _, r in effects.ate_table.iterrows()}
    except Exception:
        return {}


def subset_stability_test(data, n_subsets=20, subset_frac=0.8,
                           learner="rf", verbose=True, n_jobs=-1,
                           n_rows=4, n_cols=6):
    """
    Re-estimate ATE on random subsets to check stability. Parallelised.

    Parameters
    ----------
    n_jobs : int
        Parallel workers. -1 uses all cores.
    """
    if verbose:
        print(f"\n[refutation] Subset stability test "
              f"({n_subsets} subsets, {subset_frac:.0%} each, parallel) ...")

    seeds = list(range(n_subsets))

    results = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(_run_one_subset)(seed, data, subset_frac, learner, n_rows, n_cols)
        for seed in seeds
    )

    subset_ates = {(t, o): [] for t in data.T.columns for o in data.Y.columns}
    for result in results:
        for key, ate in result.items():
            if key in subset_ates:
                subset_ates[key].append(ate)

    rows = []
    for (treatment, outcome), ates in subset_ates.items():
        if len(ates) < 3:
            continue
        ates_arr = np.array(ates)
        mean_ate = float(np.mean(ates_arr))
        std_ate  = float(np.std(ates_arr))
        cv       = std_ate / (abs(mean_ate) + 1e-8)
        flag = ("pass" if cv < 0.25 else
                "warn" if cv < 0.50 else "fail")
        rows.append({
            "treatment"     : treatment,
            "outcome"       : outcome,
            "subset_ate_mean": round(mean_ate, 4),
            "subset_ate_std": round(std_ate, 4),
            "n_subsets"     : len(ates),
            "cv"            : round(cv, 3),
            "learner"       : learner,
            "flag"          : flag,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# E-value sensitivity bounds
# ---------------------------------------------------------------------------

def evalue_row(ate, ci_low, ci_high, sd_t, sd_y):
    """
    E-value for one continuous-treatment, continuous-outcome estimate.

    Standardised contrast (one-SD change in the treatment):

        d  = |ATE| * SD(T) / SD(Y)
        RR = exp(0.91 * d)
        E  = RR + sqrt(RR * (RR - 1))

    The CI E-value uses the confidence limit closest to the null and is 1
    when the interval contains zero (VanderWeele & Ding 2017).
    """
    if not np.isfinite(ate):
        raise ValueError("ATE not identified")
    if not (np.isfinite(sd_t) and sd_t > 1e-12):
        raise ValueError(f"SD(T) must be positive and finite, got {sd_t}")
    if not (np.isfinite(sd_y) and sd_y > 1e-12):
        raise ValueError(f"SD(Y) must be positive and finite, got {sd_y}")

    scale = sd_t / sd_y
    d = abs(ate) * scale
    rr = np.exp(0.91 * d)
    ev = rr + np.sqrt(rr * (rr - 1))

    if ci_low <= 0.0 <= ci_high:
        ev_ci, d_ci = 1.0, 0.0
    else:
        near = ci_low if ate > 0 else ci_high
        d_ci = abs(near) * scale
        rr_ci = np.exp(0.91 * d_ci)
        ev_ci = rr_ci + np.sqrt(rr_ci * (rr_ci - 1))

    interp = ("robust" if ev >= 2.0 else
              "moderate" if ev >= 1.5 else "fragile")
    return {"d": d, "d_ci": d_ci, "evalue": ev, "evalue_ci": ev_ci,
            "interpretation": interp}


def evalue_sensitivity(effects, data, verbose=True):
    """
    E-value (VanderWeele & Ding 2017) for all ATE estimates, on the
    standardised contrast d = |ATE| * SD(T) / SD(Y) (see evalue_row).

    `data` is required: an unstandardised E-value has no interpretation for
    unitless proxies. SDs use np.nanstd (ddof=0) over the same rows passed to the estimator.
    """
    if data is None or not hasattr(data, "Y") or not hasattr(data, "T"):
        raise ValueError("evalue_sensitivity needs `data` with T and Y "
                         "to standardise the contrast.")
    if verbose:
        print("\n[refutation] Computing E-values (d = |ATE|*SD(T)/SD(Y))...")

    sd_y = {c: float(np.nanstd(data.Y[c].values)) for c in data.Y.columns}
    sd_t = {c: float(np.nanstd(data.T[c].values)) for c in data.T.columns}

    rows = []
    for _, row in effects.ate_table.iterrows():
        t, y = row["treatment"], row["outcome"]
        try:
            r = evalue_row(row["ATE"], row["CI_low"], row["CI_high"],
                           sd_t[t], sd_y[y])
        except (KeyError, ValueError) as exc:
            if verbose:
                print(f"  [{t} -> {y}] E-value not computed: {exc}")
            r = {"d": np.nan, "d_ci": np.nan, "evalue": np.nan,
                 "evalue_ci": np.nan, "interpretation": "not computed"}
        rows.append({
            "treatment"      : t,
            "outcome"        : y,
            "ate"            : round(float(row["ATE"]), 4),
            "treatment_sd"   : round(sd_t.get(t, np.nan), 6),
            "outcome_sd"     : round(sd_y.get(y, np.nan), 6),
            "d_std"          : round(float(r["d"]), 4),
            "evalue"         : round(float(r["evalue"]), 3),
            "evalue_ci"      : round(float(r["evalue_ci"]), 3),
            "interpretation" : r["interpretation"],
        })
        if verbose:
            print(f"  [{t} -> {y}] ATE={row['ATE']:+.4f} d={r['d']:.3f} "
                  f"E={r['evalue']:.3f} [{r['interpretation']}]")

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_all_refutations(
    data,
    residuals,
    effects,
    n_placebo=50,
    n_subsets=20,
    learner="stacking4",
    verbose=True,
    n_jobs=-1,
    n_rows=4,
    n_cols=6,
    refute_learner=None,
):
    """
    Run all four refutation tests with parallelised placebo and subset loops.

    learner : nuisance learner of the MAIN estimate. The random-confounder
        test always uses it, because it compares the refitted ATE with the
        reported ATE and must change only one thing (the noise column).
    refute_learner : learner for the placebo and subset-stability refits.
        Defaults to `learner`. A cheaper learner (e.g. "rf") may be chosen
        for compute reasons; it is recorded in every output row.
    """
    refute_learner = refute_learner or learner
    report = RefutationReport()

    report.placebo_df = placebo_test(
        data, n_permutations=n_placebo, learner=refute_learner,
        verbose=verbose, n_jobs=n_jobs, n_rows=n_rows, n_cols=n_cols,
        effects=effects)

    report.random_df = random_confounder_test(
        data, residuals, effects, verbose=verbose,
        learner=learner, n_rows=n_rows, n_cols=n_cols)

    report.subset_df = subset_stability_test(
        data, n_subsets=n_subsets, learner=refute_learner,
        verbose=verbose, n_jobs=n_jobs, n_rows=n_rows, n_cols=n_cols)

    report.evalue_df = evalue_sensitivity(effects, data=data, verbose=verbose)

    report.print_summary()
    return report
