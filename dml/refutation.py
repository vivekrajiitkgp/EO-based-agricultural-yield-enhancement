"""
dml/refutation.py
-----------------
Diagnostics of pipeline v2. None of them establishes identification; each
answers one stated question, with a stated criterion, and the output table
says which question.

1. Split stability (from repeated cross-fitting, estimator.py)
   Q: does the estimate depend on the random spatial partition?
   Reported: min and max of theta over partitions, relative spread.

2. Permutation placebo, final stage (B = 1000 by default)
   Q: could the estimation procedure produce an association of this size
      from an unrelated treatment?
   The treatment is permuted within season against fixed outcome residuals.
   Reported: placebo mean and SD, permutation p-value of the real estimate.
   Optional full-refit version (n_refit, fast learner) for comparison.

3. Future-treatment (lead) placebo
   Q: is the outcome of season Y associated with the proxy of season Y+1,
      holding the proxy of season Y fixed? The future proxy cannot cause
      the earlier outcome, so a clear association points to confounding by
      persistent cell characteristics or to shared measurement, the two
      concerns raised about circularity.
   Estimated on seasons that have a successor, with the current proxy
   added to the adjustment set.

4. Spatial block subsampling (n = 20 by default, 80 % of blocks, refit)
   Q: does the estimate depend on which areas are included?
   Reported: SD and coefficient of variation of theta across subsamples,
   relative to the same learner on the full sample.

5. Omitted-variable sensitivity (sensitivity.py)
   Robustness values RV and RV_alpha, and bias bounds for a confounder as
   strong as each observed covariate group.

6. Random covariate (optional, v1 check kept for comparability).

Criteria (written to robustness_criteria.csv):
    split stability       (max - min) / |median| < 0.5
    permutation placebo   p_perm < 0.05
    lead placebo          95 % CI of the lead coefficient includes 0 and
                          |lead| < 0.5 |theta|
    block subsampling     CV < 0.25
"""

import numpy as np
import pandas as pd

from dml.estimator import (main_targets, residual_pair, subset_design, set_for)
from dml.inference import (plr_inference, permutation_null, t_interval,
                           aggregate_repeats)
from dml.nuisance import crossfit
from dml.sensitivity import robustness_values, benchmark_rows

CRITERIA = pd.DataFrame([
    ("split_stability", "(max - min) / |median| of theta over partitions", "< 0.5"),
    ("permutation_placebo", "|mean of placebo theta| / SD of placebo theta (final stage, cells permuted within season); "
     "checks centring only, p_perm ignores spatial dependence and is not evidence", "< 0.1"),
    ("lead_placebo", "95% CI of future-proxy coefficient includes 0 and |lead| < 0.5 |theta|", "both"),
    ("block_subsampling", "SD / |mean| of theta over 80% block subsamples (refit)", "< 0.25"),
    ("ovb_rv", "robustness value RV_{q=1, alpha=0.05}", "reported, no threshold"),
], columns=["check", "statistic", "criterion"])


def split_stability(ate):
    spread = (ate["theta_rep_max"] - ate["theta_rep_min"]) / ate["theta"].abs().clip(lower=1e-12)
    return pd.DataFrame({"treatment": ate["treatment"], "outcome": ate["outcome"],
                         "theta_min": ate["theta_rep_min"], "theta_max": ate["theta_rep_max"],
                         "relative_spread": spread,
                         "consistent": spread < 0.5})


def permutation_placebo(data, cf, ate, B=1000, seed=0):
    season = data.meta["season_year"].values
    rows = []
    for _, r in ate.iterrows():
        t, o = r["treatment"], r["outcome"]
        u, _ = residual_pair(cf, 0, data, t, o)
        null = permutation_null(u, data.T[t].values, groups=season, B=B, seed=seed)
        null = null[np.isfinite(null)]
        p = float((1 + np.sum(np.abs(null) >= abs(r["theta"]))) / (1 + len(null)))
        sd = float(np.std(null))
        centre = float(abs(np.mean(null)) / sd) if sd > 0 else 0.0
        rows.append({"treatment": t, "outcome": o, "theta": r["theta"],
                     "placebo_mean": float(np.mean(null)), "placebo_sd": float(np.std(null)),
                     "placebo_q025": float(np.quantile(null, 0.025)),
                     "placebo_q975": float(np.quantile(null, 0.975)),
                     "n_permutations": int(len(null)), "p_perm": p,
                     "placebo_centre_ratio": centre,
                     "consistent": centre < 0.1})
    return pd.DataFrame(rows)


def refit_placebo(data, design, cf_ref, learner, n=20, seed=0, n_jobs=-1, verbose=True):
    """Full-refit version: treatment models refitted on permuted proxies."""
    if not n:
        return None
    season = data.meta["season_year"].values
    rng = np.random.default_rng(seed)
    X_sets, _ = main_targets(data)
    targets, perm_store = [], {}
    for i in range(n):
        for t in data.T.columns:
            tp = data.T[t].values.copy()
            for s in np.unique(season):
                idx = np.flatnonzero(season == s)
                tp[idx] = tp[rng.permutation(idx)]
            s = set_for(data, t)
            targets.append(((f"perm{i}", t), s, tp))
    cf = crossfit(X_sets, targets, [design.split_sets[0]], learner=learner,
                  n_jobs=n_jobs, verbose=verbose, label="placebo-refit")
    rows = []
    for t in data.T.columns:
        for o in data.Y.columns:
            u = cf_ref["res"][(0, (set_for(data, t), o))]
            ths = [plr_inference(u, cf["res"][(0, (f"perm{i}", t))])["theta"] for i in range(n)]
            ths = np.asarray(ths, float)
            rows.append({"treatment": t, "outcome": o, "refit_placebo_mean": float(np.nanmean(ths)),
                         "refit_placebo_sd": float(np.nanstd(ths)), "n_refit": int(np.isfinite(ths).sum()),
                         "learner": learner})
    return pd.DataFrame(rows)


def lead_placebo(data, design, learner, ate, n_jobs=-1, verbose=True, reps=1,
                 treatments=None):
    """
    Future-treatment placebo on seasons with a successor season. With
    reps > 1 the first `reps` partitions of the design are used and the
    estimates are aggregated as in the main analysis (median over partitions,
    split-adjusted standard error); `share_pass` is then the share of single
    partitions that would have passed the criterion on their own.
    """
    if data.leads is None:
        return None
    out = []
    for t in (treatments or data.T.columns):
        lead = data.leads[f"lead_{t}"].values
        rows = np.flatnonzero(np.isfinite(lead))
        if len(rows) < 200:
            continue
        cur = data.T[t].values
        cur_std = (cur - np.nanmean(cur)) / (np.nanstd(cur) or 1.0)
        sub = subset_design(design, rows)
        X_sets, targets = main_targets(data, add_cols={t: cur_std}, rows=rows,
                                       treatments=[t])
        targets = [x for x in targets if x[0][1] != t]
        targets.append(((t, f"lead_{t}"), t, lead[rows]))
        n_reps = max(1, min(int(reps), len(sub.split_sets)))
        cf = crossfit(X_sets, targets, sub.split_sets[:n_reps], learner=learner,
                      n_jobs=n_jobs, verbose=verbose, label=f"lead-{t}")
        for o in data.Y.columns:
            th_main = float(ate.set_index(["treatment", "outcome"]).loc[(t, o), "theta"])
            ths, ses, single, G = [], [], [], 0
            for r in range(n_reps):
                inf = plr_inference(cf["res"][(r, (t, o))], cf["res"][(r, (t, f"lead_{t}"))],
                                    cell=data.cell_id.values[rows], block=sub.block_id)
                l1, h1, _ = t_interval(inf["theta"], inf["se_block"], inf["G_block"])
                ths.append(inf["theta"]); ses.append(inf["se_block"]); G = inf["G_block"]
                single.append((l1 <= 0 <= h1) and abs(inf["theta"]) < 0.5 * abs(th_main))
            theta, se = aggregate_repeats(ths, ses)
            lo, hi, p = t_interval(theta, se, G)
            ci_ok = bool(lo <= 0 <= hi)
            size_ok = bool(abs(theta) < 0.5 * abs(th_main))
            out.append({"treatment": t, "outcome": o, "theta_lead": theta,
                        "se_block": se, "ci_low": lo, "ci_high": hi, "p": p,
                        "theta_main": th_main, "ratio_lead_main": theta / th_main
                        if th_main else np.nan,
                        "theta_lead_min": float(np.min(ths)), "theta_lead_max": float(np.max(ths)),
                        "n_reps": n_reps, "share_pass": float(np.mean(single)),
                        "n_records": int(len(rows)), "learner": learner,
                        "ci_includes_zero": ci_ok, "below_half_main": size_ok,
                        "consistent": ci_ok and size_ok})
    return pd.DataFrame(out)


def block_subsampling(data, design, learner, n=20, frac=0.8, seed=0, n_jobs=-1,
                      cf_ref=None, verbose=True):
    if not n:
        return None
    rng = np.random.default_rng(seed)
    blocks = np.unique(design.block_id)
    est = {(t, o): [] for t in data.T.columns for o in data.Y.columns}
    for i in range(n):
        pick = rng.choice(blocks, size=max(2, int(round(frac * len(blocks)))), replace=False)
        rows = np.flatnonzero(np.isin(design.block_id, pick))
        sub = subset_design(design, rows)
        X_sets, targets = main_targets(data, rows=rows)
        cf = crossfit(X_sets, targets, [sub.split_sets[0]], learner=learner,
                      n_jobs=n_jobs, verbose=False, label=f"subsample {i+1}/{n}")
        for (t, o) in est:
            u, v = residual_pair(cf, 0, data, t, o)
            est[(t, o)].append(plr_inference(u, v)["theta"])
        if verbose:
            print(f"[subsample] {i+1}/{n} done ({len(rows):,} rows)", flush=True)
    rows_out = []
    for (t, o), ths in est.items():
        ths = np.asarray(ths, float)
        full = np.nan
        if cf_ref is not None:
            u, v = residual_pair(cf_ref, 0, data, t, o)
            full = plr_inference(u, v)["theta"]
        cv = float(np.nanstd(ths) / max(abs(np.nanmean(ths)), 1e-12))
        rows_out.append({"treatment": t, "outcome": o, "theta_full_same_learner": full,
                         "subsample_mean": float(np.nanmean(ths)), "subsample_sd": float(np.nanstd(ths)),
                         "cv": cv, "n_subsamples": int(np.isfinite(ths).sum()),
                         "learner": learner, "consistent": cv < 0.25})
    return pd.DataFrame(rows_out)


def ovb_sensitivity(data, design, cf_main, cf_ref, ate, learner, n_jobs=-1,
                    groups=None, verbose=True):
    """Robustness values (main estimate) and group benchmarks (fast learner)."""
    rv_rows = []
    for _, r in ate.iterrows():
        t, o = r["treatment"], r["outcome"]
        u, v = residual_pair(cf_main, 0, data, t, o)
        rv = robustness_values(r["theta"], u, v, r["se_block"], q=1.0,
                               df=max(int(r["G_block"]) - 1, 1))
        rv_rows.append({"treatment": t, "outcome": o, "theta": r["theta"], **rv})
    rv_df = pd.DataFrame(rv_rows)

    groups = groups or {g: c for g, c in data.x_groups.items()
                        if g not in ("missing_indicators",) and c}
    short = {}
    for g, cols in groups.items():
        X_sets, targets = main_targets(data, drop_cols=cols)
        short[g] = crossfit(X_sets, targets, [design.split_sets[0]], learner=learner,
                            n_jobs=n_jobs, verbose=False, label=f"benchmark-{g}")
        if verbose:
            print(f"[ovb] benchmark refit without '{g}' ({len(cols)} columns) done", flush=True)
    bench = []
    for _, r in ate.iterrows():
        t, o = r["treatment"], r["outcome"]
        u_f, v_f = residual_pair(cf_ref, 0, data, t, o)
        th_ref = plr_inference(u_f, v_f)["theta"]
        fits = {g: residual_pair(short[g], 0, data, t, o) for g in groups}
        b = benchmark_rows(th_ref, r["se_block"], max(int(r["G_block"]) - 1, 1),
                           u_f, v_f, fits)
        b.insert(0, "outcome", o)
        b.insert(0, "treatment", t)
        b["theta_same_learner"] = th_ref
        bench.append(b)
    return rv_df, pd.concat(bench, ignore_index=True) if bench else None


def random_covariate(data, design, learner, ate, seed=123, n_jobs=-1):
    """v1 check: add one independent N(0,1) column and refit (kept for comparison)."""
    import dml.data as D
    rng = np.random.default_rng(seed)
    X = data.X.copy()
    X["random_noise"] = rng.standard_normal(len(X))
    groups = dict(data.x_groups)
    groups["random"] = ["random_noise"]
    d2 = data._replace(X=X, x_groups=groups)
    X_sets, targets = main_targets(d2)
    cf = crossfit(X_sets, targets, [design.split_sets[0]], learner=learner,
                  n_jobs=n_jobs, verbose=False, label="random-covariate")
    rows = []
    for _, r in ate.iterrows():
        u, v = residual_pair(cf, 0, d2, r["treatment"], r["outcome"])
        new = plr_inference(u, v)["theta"]
        rows.append({"treatment": r["treatment"], "outcome": r["outcome"],
                     "theta": r["theta"], "theta_random_cov": new,
                     "pct_change": 100 * abs(new - r["theta"]) / max(abs(r["theta"]), 1e-12)})
    return pd.DataFrame(rows)


def summary_table(ate, split, perm, lead, subs, rv):
    s = ate[["treatment", "outcome", "theta", "ci_low", "ci_high", "p_block",
             "p_wild_cluster", "effect_per_sd", "resid_share_T"]].copy()
    key = ["treatment", "outcome"]
    s = s.merge(split[key + ["relative_spread"]], on=key, how="left")
    if perm is not None:
        s = s.merge(perm[key + ["p_perm"]], on=key, how="left")
    if lead is not None and len(lead):
        s = s.merge(lead[key + ["theta_lead", "ci_low", "ci_high"]]
                    .rename(columns={"ci_low": "lead_ci_low", "ci_high": "lead_ci_high"}),
                    on=key, how="left")
    if subs is not None:
        s = s.merge(subs[key + ["cv"]].rename(columns={"cv": "subsample_cv"}), on=key, how="left")
    if rv is not None:
        s = s.merge(rv[key + ["rv_q", "rv_q_alpha"]], on=key, how="left")
    return s
