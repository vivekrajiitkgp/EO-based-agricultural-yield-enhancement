"""
dml/heterogeneity.py
--------------------
Conditional (spatially varying) estimates and the tests that say whether
they carry information.

Forest: EconML CausalForestDML on the cross-fitted residuals of the main
estimate (partition 0), with identity nuisance models so that the forest
sees exactly the residuals behind the average. The effect modifiers are the
adjustment set X; geographic coordinates are NOT included by default (in
v1 they were, so part of each map was driven by location itself). Use
coords=True to reproduce v1 maps.

How the forest relates to the average (R2.9):
    * the partially linear theta is a variance-weighted average of
      theta(X) (weights Var(T | X)); the forest mean is an unweighted
      average, so the two differ when heterogeneity correlates with the
      residual treatment variance. Both are reported side by side.
    * whether the surface is informative is tested with out-of-fold
      forest predictions tau_cf (forest refitted K times, each time without
      the fold it predicts):
        best linear predictor (BLP) calibration test
            u = alpha * mean(tau_cf) * v + beta * (tau_cf - mean(tau_cf)) * v + e
            beta > 0 and significant: the forest ranks cells by their
            effect better than chance; beta near 0: the map is noise.
        sorted group effects (GATES): theta within quintiles of tau_cf.
      Both use block-clustered standard errors, so spatial dependence is
      taken into account. Pointwise forest intervals (bootstrap of little
      bags) do not account for it and are labelled accordingly.

Without EconML (e.g. on a minimal test machine) a weighted R-learner random
forest is used: target u / v, weights v^2. It gives point estimates only.
"""

from collections import namedtuple

import numpy as np
import pandas as pd

CATEResult = namedtuple("CATEResult", [
    "treatment", "outcome", "cate", "cate_ci_low", "cate_ci_high", "estimator",
])


def _have_econml():
    try:
        import econml  # noqa: F401
        return True
    except Exception:
        return False


def _fit_forest(u, v, X, n_estimators, min_leaf, seed, n_jobs, inference=True):
    if _have_econml():
        from econml.dml import CausalForestDML
        from sklearn.dummy import DummyRegressor
        est = CausalForestDML(
            model_y=DummyRegressor(strategy="constant", constant=0.0),
            model_t=DummyRegressor(strategy="constant", constant=0.0),
            discrete_treatment=False, cv=1,
            n_estimators=n_estimators, min_samples_leaf=min_leaf,
            honest=True, inference=inference, random_state=seed, n_jobs=n_jobs)
        est.fit(u.reshape(-1, 1), v.reshape(-1, 1), X=X)
        return ("econml", est)
    from sklearn.ensemble import RandomForestRegressor
    vv = np.where(np.abs(v) < 1e-6, np.sign(v + 1e-12) * 1e-6, v)
    rf = RandomForestRegressor(n_estimators=min(n_estimators, 300),
                               min_samples_leaf=max(min_leaf, 50),
                               max_features=0.33, random_state=seed, n_jobs=n_jobs)
    rf.fit(X, u / vv, sample_weight=v * v)
    return ("rlearner", rf)


def _predict(model, X, intervals=False):
    kind, est = model
    if kind == "econml":
        tau = est.effect(X).ravel()
        if intervals:
            lo, hi = est.effect_interval(X, alpha=0.05)
            return tau, np.ravel(lo), np.ravel(hi)
        return tau, None, None
    tau = est.predict(X)
    nan = np.full(len(tau), np.nan)
    return tau, (nan if intervals else None), (nan if intervals else None)


def fit_cate(treatment, outcome, u, v, X, index, n_estimators=500, min_leaf=10,
             seed=42, n_jobs=-1):
    model = _fit_forest(np.asarray(u, float), np.asarray(v, float), X,
                        n_estimators, min_leaf, seed, n_jobs, inference=True)
    tau, lo, hi = _predict(model, X, intervals=True)
    s = lambda a, n: pd.Series(a, index=index, name=n)
    return CATEResult(treatment, outcome,
                      s(tau, f"cate_{treatment}_{outcome}"),
                      s(lo, f"cate_ci_low_{treatment}_{outcome}"),
                      s(hi, f"cate_ci_high_{treatment}_{outcome}"),
                      model[1])


def crossfit_cate(u, v, X, splits, n_estimators=200, min_leaf=10, seed=42,
                  n_jobs=-1):
    """Out-of-fold forest predictions (each fold predicted by a forest
    fitted without it)."""
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    tau = np.full(len(u), np.nan)
    for k, (tr, te) in enumerate(splits):
        model = _fit_forest(u[tr], v[tr], X[tr], n_estimators, min_leaf,
                            seed + k, n_jobs, inference=False)
        tau[te] = _predict(model, X[te])[0]
    return tau


def _ols_cluster(y, Z, clusters):
    y = np.asarray(y, float)
    Z = np.asarray(Z, float)
    ZtZ = Z.T @ Z
    inv = np.linalg.pinv(ZtZ)
    b = inv @ (Z.T @ y)
    e = y - Z @ b
    codes = pd.factorize(np.asarray(clusters))[0]
    G = int(codes.max()) + 1
    S = np.zeros((G, Z.shape[1]))
    np.add.at(S, codes, Z * e[:, None])
    meat = S.T @ S
    V = inv @ meat @ inv * (G / (G - 1) if G > 1 else 1.0)
    return b, V, G


def calibration_tests(u, v, tau_cf, clusters, n_groups=5):
    """BLP calibration test and GATES with cluster-robust inference."""
    from scipy import stats
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    tau = np.asarray(tau_cf, float)
    ok = np.isfinite(tau)
    u, v, tau, cl = u[ok], v[ok], tau[ok], np.asarray(clusters)[ok]
    tbar = float(np.mean(tau))
    Z = np.column_stack([tbar * v, (tau - tbar) * v])
    b, V, G = _ols_cluster(u, Z, cl)
    se = np.sqrt(np.diag(V))
    df = max(G - 1, 1)
    blp = {"alpha_mean_pred": b[0], "alpha_se": se[0],
           "beta_differential": b[1], "beta_se": se[1],
           "beta_p_one_sided": float(stats.t.sf(b[1] / se[1], df)) if se[1] > 0 else np.nan,
           "G": G}
    q = pd.qcut(tau, n_groups, labels=False, duplicates="drop")
    groups = np.unique(q)
    Zg = np.column_stack([v * (q == g) for g in groups])
    bg, Vg, _ = _ols_cluster(u, Zg, cl)
    seg = np.sqrt(np.diag(Vg))
    gates = pd.DataFrame({"group": groups + 1, "theta": bg, "se": seg,
                          "tau_cf_mean": [tau[q == g].mean() for g in groups],
                          "n": [int((q == g).sum()) for g in groups]})
    if len(groups) >= 2:
        c = np.zeros(len(groups)); c[-1], c[0] = 1, -1
        d = float(c @ bg)
        sd = float(np.sqrt(c @ Vg @ c))
        blp["gates_top_minus_bottom"] = d
        blp["gates_top_minus_bottom_se"] = sd
        blp["gates_top_minus_bottom_p"] = float(2 * stats.t.sf(abs(d / sd), df)) if sd > 0 else np.nan
    return blp, gates


def cell_summary(cate, cell_id, season):
    """
    Record-level and cell-level descriptions of a conditional surface.
    Sign classes (+/- 0.5 SD) describe the distribution of the estimates;
    they are not tests. ci_excludes_zero uses pointwise intervals that do
    not account for spatial dependence.
    """
    df = pd.DataFrame({"cate": cate.cate.values,
                       "lo": cate.cate_ci_low.values,
                       "hi": cate.cate_ci_high.values,
                       "cell_id": np.asarray(cell_id),
                       "season": np.asarray(season)})
    df = df[np.isfinite(df["cate"])]
    sd_rec = df["cate"].std()
    cls = lambda x, sd: np.where(x > 0.5 * sd, "positive",
                                 np.where(x < -0.5 * sd, "negative", "neutral"))
    df["sign_class"] = cls(df["cate"], sd_rec)
    cells = df.groupby("cell_id").agg(cate=("cate", "mean"), lo=("lo", "mean"),
                                      hi=("hi", "mean"), n_seasons=("season", "nunique"))
    sd_cell = cells["cate"].std()
    cells["sign_class"] = cls(cells["cate"], sd_cell)
    has_ci = df["lo"].notna().any()
    row = {"treatment": cate.treatment, "outcome": cate.outcome,
           "records": int(len(df)), "unique_cells": int(len(cells)),
           "cate_mean": float(df["cate"].mean()), "cate_sd_records": float(sd_rec),
           "cate_sd_cells": float(sd_cell),
           "within_cell_sd_share": float(1 - cells["cate"].var() / df["cate"].var())
           if df["cate"].var() > 0 else np.nan}
    for lvl, d in (("records", df), ("cells", cells)):
        for c in ("positive", "neutral", "negative"):
            row[f"{lvl}_{c}"] = int((d["sign_class"] == c).sum())
    if has_ci:
        row["records_ci_excludes_zero_pos"] = int((df["lo"] > 0).sum())
        row["records_ci_excludes_zero_neg"] = int((df["hi"] < 0).sum())
    return row, cells.reset_index()
