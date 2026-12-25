"""
dml/robustness.py
-----------------
Post-estimation checks that reuse the cross-fitted residuals of a run, so
that each question costs seconds instead of a new nuisance fit:

    group_contrast        theta in two groups of records (e.g. observed against
                          imputed weather, winter cereals against other cells)
                          with a block-clustered test of the difference
    joint_plr             all treatment residuals entered together, i.e. each
                          association holding the other proxies fixed
    within_cell           residuals demeaned within grid cells; persistent cell
                          characteristics, observed or not, drop out
    cluster_size_table    standard errors clustered on larger blocks
    conley_se             spatial HAC standard errors (Bartlett kernel)
    score_ranges          autocorrelation range of residuals and of the
                          orthogonal score that enters the variance
    forest_importance     share of the split-induced heterogeneity attributed to
                          each covariate of a causal forest
    irrigation_character  what the dry-season NDVI proxy measures: agreement
                          with WorldCereal within land-cover classes, before and
                          after adjustment, persistence, radar comparison
    proxy_variation       where the variation that identifies theta lies: AUC of
                          the residual, of its magnitude and of the
                          between-season SD of the proxy, with block bootstrap
                          intervals, and theta without the largest residuals

All functions take residuals u (outcome) and v (treatment) per partition and
aggregate over partitions as the main analysis does (median, split-adjusted
standard error).
"""

import numpy as np
import pandas as pd
from scipy import stats

from dml.estimator import residual_pair
from dml.folds import (make_blocks, local_xy_km, empirical_variogram,
                       fit_exponential_range)
from dml.heterogeneity import _ols_cluster
from dml.inference import (plr_theta, clustered_se, aggregate_repeats, t_interval,
                           wild_cluster_bootstrap_p)
from dml.validation import _auc


def _pairs(cf, data, t, o, n_reps):
    return [residual_pair(cf, r, data, t, o) for r in range(n_reps)]


def _agg(thetas, ses, G, alpha=0.05):
    th, se = aggregate_repeats(thetas, ses)
    lo, hi, p = t_interval(th, se, G, alpha)
    return {"theta": th, "se_block": se, "ci_low": lo, "ci_high": hi, "p": p}


# ---------------------------------------------------------------------------
# Groups of records
# ---------------------------------------------------------------------------

def group_contrast(pairs, mask, clusters):
    """
    theta(mask), theta(~mask) and their difference from
        u = theta_1 * v * mask + theta_0 * v * (1 - mask) + e
    with one cluster-robust covariance matrix for both coefficients.
    """
    mask = np.asarray(mask, bool)
    b1, s1, b0, s0, d, sd, G = [], [], [], [], [], [], 0
    c = np.array([1.0, -1.0])
    for u, v in pairs:
        b, V, G = _ols_cluster(u, np.column_stack([v * mask, v * ~mask]), clusters)
        b1.append(b[0]); s1.append(np.sqrt(V[0, 0]))
        b0.append(b[1]); s0.append(np.sqrt(V[1, 1]))
        d.append(c @ b); sd.append(np.sqrt(c @ V @ c))
    out = {"n_in": int(mask.sum()), "n_out": int((~mask).sum()), "G": G}
    for name, th, se in (("in", b1, s1), ("out", b0, s0), ("diff", d, sd)):
        a = _agg(th, se, G)
        out.update({f"theta_{name}": a["theta"], f"se_{name}": a["se_block"],
                    f"ci_low_{name}": a["ci_low"], f"ci_high_{name}": a["ci_high"],
                    f"p_{name}": a["p"]})
    return out


def joint_plr(cf, data, outcome, n_reps, clusters, x_set="base"):
    """
    Regression of the outcome residual on the residuals of all treatments,
    every nuisance model using the same adjustment set. The coefficient of one
    proxy then holds the other proxies fixed (linearly).
    """
    treats = list(data.T.columns)
    B, S, G = [], [], 0
    for r in range(n_reps):
        u = cf["res"][(r, (x_set, outcome))]
        V = np.column_stack([cf["res"][(r, (x_set, t))] for t in treats])
        b, C, G = _ols_cluster(u, V, clusters)
        B.append(b); S.append(np.sqrt(np.diag(C)))
    B, S = np.array(B), np.array(S)
    rows = []
    for j, t in enumerate(treats):
        a = _agg(B[:, j], S[:, j], G)
        sd_t, sd_y = float(np.std(data.T[t])), float(np.std(data.Y[outcome]))
        single = np.median([plr_theta(cf["res"][(r, (x_set, outcome))],
                                      cf["res"][(r, (x_set, t))]) for r in range(n_reps)])
        rows.append({"treatment": t, "outcome": outcome, **a, "G": G,
                     "std_effect_per_sd": a["theta"] * sd_t / sd_y,
                     "theta_one_at_a_time_same_x": float(single)})
    return pd.DataFrame(rows)


def within_cell(pairs, cell, clusters):
    """
    Residual-on-residual regression after removing the cell mean of both
    residuals (cells observed in at least two seasons). The slope uses only
    changes between seasons within a cell, so that persistent
    characteristics of a cell, including unobserved ones, cannot contribute.
    A nonlinear dependence of the nuisance functions on such characteristics
    is removed only to first order. Also returns the between-cell slope.
    """
    cell = pd.factorize(np.asarray(cell))[0]
    n = np.bincount(cell)
    keep = n[cell] >= 2
    cl = np.asarray(clusters)
    out = {}
    w_th, w_se, b_th, b_se, share, G = [], [], [], [], [], 0
    for u, v in pairs:
        mu = np.bincount(cell, weights=u) / n
        mv = np.bincount(cell, weights=v) / n
        uw, vw = (u - mu[cell])[keep], (v - mv[cell])[keep]
        th = plr_theta(uw, vw)
        se, G = clustered_se(uw, vw, th, cl[keep])
        w_th.append(th); w_se.append(se)
        share.append(float(np.sum(vw ** 2) / np.sum(v[keep] ** 2)))
        ub, vb = mu[cell][keep], mv[cell][keep]
        th = plr_theta(ub, vb)
        se, _ = clustered_se(ub, vb, th, cl[keep])
        b_th.append(th); b_se.append(se)
    for name, th, se in (("within", w_th, w_se), ("between", b_th, b_se)):
        a = _agg(th, se, G)
        out.update({f"theta_{name}": a["theta"], f"se_{name}": a["se_block"],
                    f"ci_low_{name}": a["ci_low"], f"ci_high_{name}": a["ci_high"],
                    f"p_{name}": a["p"]})
    out.update({"n_records": int(keep.sum()), "n_cells": int(len(np.unique(cell[keep]))),
                "within_share_of_residual_variance": float(np.median(share)), "G": G})
    return out


# ---------------------------------------------------------------------------
# Spatial dependence
# ---------------------------------------------------------------------------

def conley_se(u, v, theta, x_km, y_km, cutoff_km, chunk=2000):
    """
    Spatial HAC standard error with a Bartlett kernel 1 - d / cutoff. Scores
    are first summed over records at the same location, so that seasons of a
    cell are fully dependent.
    """
    psi = (u - theta * v) * v
    loc = pd.factorize(pd.Series(np.round(x_km, 4)).astype(str) + "_"
                       + pd.Series(np.round(y_km, 4)).astype(str))[0]
    m = loc.max() + 1
    s = np.bincount(loc, weights=psi, minlength=m)
    cnt = np.bincount(loc, minlength=m)
    xs = np.bincount(loc, weights=x_km, minlength=m) / cnt
    ys = np.bincount(loc, weights=y_km, minlength=m) / cnt
    tot = 0.0
    for a in range(0, m, chunk):
        d = np.hypot(xs[a:a + chunk, None] - xs[None], ys[a:a + chunk, None] - ys[None])
        k = np.clip(1.0 - d / cutoff_km, 0.0, None)
        tot += float(s[a:a + chunk] @ (k @ s))
    return float(np.sqrt(max(tot, 0.0)) / np.sum(v * v))


def cluster_size_table(pairs, lon, lat, sizes=(2, 3, 4, 5, 6, 8), cutoffs=(2, 3, 5, 8),
                       wcb_draws=1999):
    """Same residuals and estimate; only the assumed dependence length changes."""
    x, y = local_xy_km(lon, lat)
    rows = []
    for km in sizes:
        bid, _, _ = make_blocks(lon, lat, km)
        ths, ses, ps, G = [], [], [], 0
        for r, (u, v) in enumerate(pairs):
            th = plr_theta(u, v)
            se, G = clustered_se(u, v, th, bid)
            ths.append(th); ses.append(se)
            if wcb_draws:
                ps.append(wild_cluster_bootstrap_p(u, v, bid, B=wcb_draws, seed=r)[0])
        rows.append({"method": "block clusters", "length_km": km, "G": G,
                     **_agg(ths, ses, G),
                     "p_wild_cluster": float(np.median(ps)) if ps else np.nan})
    for km in cutoffs:
        ths = [plr_theta(u, v) for u, v in pairs]
        ses = [conley_se(u, v, th, x, y, km) for (u, v), th in zip(pairs, ths)]
        th, se = aggregate_repeats(ths, ses)
        rows.append({"method": "Conley (Bartlett)", "length_km": km, "theta": th,
                     "se_block": se, "ci_low": th - 1.96 * se, "ci_high": th + 1.96 * se,
                     "p": float(2 * stats.norm.sf(abs(th / se))) if se > 0 else np.nan})
    return pd.DataFrame(rows)


def score_ranges(cf, data, pairs_list, season, seed=0):
    """
    Practical autocorrelation range of u, v and of the score (u - theta v) v
    with the final learner (partition 0), pooled over within-season pairs.
    """
    x, y = local_xy_km(data.coords["longitude"].values, data.coords["latitude"].values)
    rows = []
    for t, o in pairs_list:
        u, v = residual_pair(cf, 0, data, t, o)
        th = plr_theta(u, v)
        for name, z in (("outcome residual", u), ("treatment residual", v),
                        ("score", (u - th * v) * v)):
            parts = []
            for s in np.unique(season):
                m = season == s
                parts.append(empirical_variogram(x[m], y[m], z[m], seed=seed))
            vg = pd.concat(parts)
            vg["gw"] = vg["gamma"] * vg["n_pairs"]
            vg = vg.groupby("dist_km", as_index=False).agg(gw=("gw", "sum"),
                                                           n_pairs=("n_pairs", "sum"))
            vg["gamma"] = vg["gw"] / vg["n_pairs"]
            fit = fit_exponential_range(vg)
            rows.append({"treatment": t, "outcome": o, "series": name, **fit})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Forest
# ---------------------------------------------------------------------------

def forest_importance(estimator, columns, groups):
    """
    Normalised heterogeneity importances: per covariate, and summed by
    covariate group. For EconML forests these are the depth-weighted sums of
    the heterogeneity created by each split (feature_importances_ of
    CausalForestDML); for the R-learner fallback, impurity importances.
    """
    imp = np.ravel(np.asarray(estimator.feature_importances_, float))[:len(columns)]
    imp = imp / imp.sum() if imp.sum() > 0 else imp
    lookup = {c: g for g, cols in groups.items() for c in cols}
    cov = pd.DataFrame({"covariate": columns, "importance": imp,
                        "group": [lookup.get(c, "treatment-specific") for c in columns]})
    cov = cov.sort_values("importance", ascending=False, ignore_index=True)
    cov["rank"] = np.arange(1, len(cov) + 1)
    grp = cov.groupby("group", as_index=False).agg(importance=("importance", "sum"),
                                                   n_covariates=("covariate", "size"))
    grp["importance_per_covariate"] = grp["importance"] / grp["n_covariates"]
    grp = grp.sort_values("importance", ascending=False, ignore_index=True)
    return cov, grp


# ---------------------------------------------------------------------------
# What the irrigation proxy measures
# ---------------------------------------------------------------------------

def _variance_between_cells(x, cell):
    """Between-cell share of variance (one-way ANOVA, intraclass correlation)."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    x, c = x[ok], pd.factorize(np.asarray(cell)[ok])[0]
    n = np.bincount(c)
    k = len(n)
    N = len(x)
    if k < 2 or N <= k:
        return np.nan
    mean = np.bincount(c, weights=x) / n
    msb = float(np.sum(n * (mean - x.mean()) ** 2) / (k - 1))
    msw = float(np.sum((x - mean[c]) ** 2) / (N - k))
    n0 = (N - np.sum(n ** 2) / N) / (k - 1)
    return float((msb - msw) / (msb + (n0 - 1) * msw))


def irrigation_character(data, cf=None, n_reps=1, ref_threshold=0.5):
    """
    Agreement of the irrigation proxy with WorldCereal active irrigation, by
    season and land-cover subset, for the raw proxy and for its cross-fitted
    residual (the part that identifies theta); share of variance between
    cells; composition of proxy deciles; the radar wetting share by season.
    Returns a dict of DataFrames.
    """
    from dml import proxies as P
    df = data.df_raw
    season = data.meta["season_year"].values
    t = "irrigation_proxy"
    raw = data.T[t].values.astype(float)
    ref = df["wc_irrigation"].astype(float).fillna(0).values
    lab = ref >= ref_threshold
    res = None
    if cf is not None:
        res = np.median(np.column_stack([cf["res"][(r, ("base", t))]
                                         for r in range(n_reps)]), axis=1)
    f = lambda c: df[c].astype(float).fillna(0).values
    subsets = {
        "all cells of the sample": np.ones(len(df), bool),
        "annual crops (temporary crops >= 0.5)": f("wc_tempcrops") >= 0.5,
        "winter cereals >= 0.5": f("wc_wintercereals") >= 0.5,
        "tree cover < 0.1": f("lc_tree") < 0.1,
        "annual crops and tree cover < 0.1": (f("wc_tempcrops") >= 0.5) & (f("lc_tree") < 0.1),
        "not annual crops (temporary crops < 0.5)": f("wc_tempcrops") < 0.5,
    }
    wet = {k: P.irrigation_frequency(df, P.ProxySpec(irr_mode="radar", wet_db=k)).values
           for k in (2, 3)}
    rows = []
    for name, m in subsets.items():
        for s in ["all"] + sorted(np.unique(season)):
            k = m if s == "all" else m & (season == s)
            if k.sum() < 50:
                continue
            r = {"subset": name, "season": s, "n": int(k.sum()),
                 "n_reference_irrigated": int(lab[k].sum()),
                 "auc_summer_ndvi": _auc(raw[k], lab[k]),
                 "auc_radar_wetting_2dB": _auc(wet[2][k], lab[k]),
                 "auc_radar_wetting_3dB": _auc(wet[3][k], lab[k]),
                 "mean_ndvi_reference_irrigated": float(np.mean(raw[k & lab])) if (k & lab).any() else np.nan,
                 "mean_ndvi_other": float(np.mean(raw[k & ~lab])) if (k & ~lab).any() else np.nan}
            if res is not None:
                r["auc_adjusted_residual"] = _auc(res[k], lab[k])
            rows.append(r)
    auc = pd.DataFrame(rows)

    dec = []
    for label, z in (("summer NDVI", raw), ("adjusted residual", res)):
        if z is None:
            continue
        q = pd.qcut(z, 10, labels=False, duplicates="drop")
        for d in np.unique(q):
            k = q == d
            dec.append({"variable": label, "decile": int(d) + 1, "n": int(k.sum()),
                        "mean_value": float(z[k].mean()), "mean_summer_ndvi": float(raw[k].mean()),
                        "share_worldcereal_irrigated": float(lab[k].mean()),
                        "mean_tree_cover": float(f("lc_tree")[k].mean()),
                        "mean_temporary_crops": float(f("wc_tempcrops")[k].mean()),
                        "mean_winter_cereals": float(f("wc_wintercereals")[k].mean())})
    dec = pd.DataFrame(dec)

    x = pd.DataFrame({"summer_ndvi": raw, "radar_wetting_2dB": wet[2],
                      "radar_wetting_3dB": wet[3], "vhvv_summer": f("vhvv_summer"),
                      "worldcereal_irrigation": ref, "tree_cover": f("lc_tree"),
                      "temporary_crops": f("wc_tempcrops"), "winter_cereals": f("wc_wintercereals"),
                      "elevation": f("elevation") if "elevation" in df else np.nan})
    if res is not None:
        x["adjusted_residual"] = res
    corr = x.corr(method="spearman").reset_index(names="variable")

    pers = [{"variable": "summer NDVI", "between_cell_share": _variance_between_cells(raw, data.cell_id)}]
    if res is not None:
        pers.append({"variable": "adjusted residual",
                     "between_cell_share": _variance_between_cells(res, data.cell_id)})
    for k in (2, 3):
        pers.append({"variable": f"radar wetting share {k} dB",
                     "between_cell_share": _variance_between_cells(wet[k], data.cell_id)})

    rad = []
    for s in sorted(np.unique(season)):
        k = season == s
        row = {"season": int(s), "n": int(k.sum())}
        for w in ("summer", "early"):
            if f"s1v_{w}" in df:
                nv = f(f"s1v_{w}")[k]
                row[f"valid_pairs_{w}_median"] = float(np.median(nv))
                row[f"valid_pairs_{w}_min"] = float(np.min(nv))
        for db in (2, 3):
            row[f"mean_wetting_share_{db}dB"] = float(np.nanmean(wet[db][k]))
            row[f"spearman_wetting_{db}dB_summer_ndvi"] = float(
                pd.Series(wet[db][k]).corr(pd.Series(raw[k]), method="spearman"))
        rad.append(row)
    return {"auc": auc, "deciles": dec, "correlations": corr,
            "persistence": pd.DataFrame(pers), "radar": pd.DataFrame(rad)}


def _auc_ci(x, lab, block, draws=400, seed=0, alpha=0.05):
    """AUC with a percentile interval from resampling whole blocks."""
    rng = np.random.default_rng(seed)
    x, lab, block = np.asarray(x, float), np.asarray(lab, bool), np.asarray(block)
    ids = np.unique(block)
    rows = {b: np.flatnonzero(block == b) for b in ids}
    out = []
    for _ in range(draws):
        i = np.concatenate([rows[b] for b in rng.choice(ids, len(ids))])
        if 5 < lab[i].sum() < len(i) - 5:
            out.append(_auc(x[i], lab[i]))
    lo, hi = np.percentile(out, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(_auc(x, lab)), float(lo), float(hi)


def proxy_variation(proxy, V, U, season, cell, block, reference, subsets=None,
                    draws=400, seed=0):
    """
    proxy     : raw proxy per record
    V, U      : cross-fitted treatment and outcome residuals, partitions in rows
    reference : bool per record, cell irrigated in the reference map
    subsets   : dict name -> bool mask, evaluated over all seasons

    The reference map is fixed in time, whereas V varies almost only between
    seasons. A signed residual can therefore agree with the map only in the
    season the map describes; its magnitude, and the between-season SD of the
    proxy, show whether the variation is larger on mapped irrigated cells.
    Returns (agreement, concentration) as DataFrames.
    """
    V, U = np.atleast_2d(V), np.atleast_2d(U)
    v = np.median(V, axis=0)
    lab = np.asarray(reference, bool)
    masks = {("all cells", "all"): np.ones(len(v), bool)}
    for s in np.unique(season):
        masks[("all cells", int(s))] = season == s
    for name, m in (subsets or {}).items():
        masks[(name, "all")] = np.asarray(m, bool)
    rows = []
    for (name, s), m in masks.items():
        r = {"subset": name, "season": s, "n": int(m.sum()), "n_reference": int(lab[m].sum())}
        for key, x in (("raw", proxy), ("residual", v), ("abs_residual", np.abs(v))):
            a, lo, hi = _auc_ci(np.asarray(x, float)[m], lab[m], block[m], draws, seed)
            r.update({f"auc_{key}": a, f"auc_{key}_low": lo, f"auc_{key}_high": hi})
        rows.append(r)
    d = pd.DataFrame({"x": proxy, "c": cell, "b": block, "l": lab})
    g = d.groupby("c").agg(sd=("x", "std"), n=("x", "size"), b=("b", "first"), l=("l", "first"))
    g = g[g["n"] == len(np.unique(season))]
    a, lo, hi = _auc_ci(g["sd"], g["l"], g["b"], draws, seed)
    w = (V ** 2).mean(axis=0)
    top = np.abs(v) >= np.quantile(np.abs(v), 0.9)
    con = {"auc_between_season_sd": a, "auc_between_season_sd_low": lo,
           "auc_between_season_sd_high": hi,
           "mean_between_season_sd_reference": float(g.loc[g["l"], "sd"].mean()),
           "mean_between_season_sd_other": float(g.loc[~g["l"], "sd"].mean()),
           "share_of_records_reference": float(lab.mean()),
           "share_of_residual_variance_reference": float(w[lab].sum() / w.sum()),
           "share_of_residual_variance_top_decile": float(w[top].sum() / w.sum())}
    for q in (0.99, 0.95, 0.90):
        th, se, G = [], [], 0
        for u, x in zip(U, V):
            k = np.abs(x) <= np.quantile(np.abs(x), q)
            t = plr_theta(u[k], x[k])
            e, G = clustered_se(u[k], x[k], t, block[k])
            th.append(t); se.append(e)
        r = _agg(th, se, G)
        n = int(round(100 * (1 - q)))
        con.update({f"theta_without_top_{n}pct": r["theta"],
                    f"ci_low_without_top_{n}pct": r["ci_low"],
                    f"ci_high_without_top_{n}pct": r["ci_high"]})
    return pd.DataFrame(rows), pd.DataFrame([con]).T.reset_index().set_axis(["quantity", "value"], axis=1)
