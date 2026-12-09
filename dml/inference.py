"""
dml/inference.py
----------------
Final stage and inference of the partially linear DML estimator
(Chernozhukov et al. 2018), written out in NumPy so that every number in
the output tables can be traced.

Given cross-fitted residuals  u = Y - l(X)  and  v = T - m(X):

    theta = sum(u v) / sum(v^2)                      (DML2 / partialling out)
    psi_i = (u_i - theta v_i) v_i                    (Neyman-orthogonal score)
    J     = mean(v^2)
    Var(theta) = (1 / (n J)^2) * sum_g (sum_{i in g} psi_i)^2

with clusters g:
    "hc"    every record its own cluster (the v1 assumption)
    "cell"  all seasons of a grid cell
    "block" all records in a square spatial block (default for inference;
            nests the cell clusters, Bester, Conley and Hansen 2011)

A small-sample factor G / (G - 1) is applied and intervals use the t
distribution with G - 1 degrees of freedom.

Repeated cross-fitting: with estimates theta_r and standard errors s_r over
R random partitions, the reported estimate is the median and the standard
error is sqrt(median(s_r^2 + (theta_r - theta_med)^2)), which adds the
variation due to sample splitting (Chernozhukov et al. 2018, sec. 3.4).
"""

import numpy as np
import pandas as pd
from scipy import stats


def plr_theta(u, v):
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    den = float(np.sum(v * v))
    if den <= 1e-12:
        return np.nan
    return float(np.sum(u * v) / den)


def _codes(clusters):
    return pd.factorize(np.asarray(clusters))[0]


def clustered_se(u, v, theta, clusters=None):
    """
    Standard error of theta with cluster-robust variance. clusters=None
    gives the heteroskedasticity-robust (HC1-type) standard error.
    Returns (se, G).
    """
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    n = len(u)
    psi = (u - theta * v) * v
    J = float(np.mean(v * v))
    if clusters is None:
        G = n
        s = psi
    else:
        codes = _codes(clusters)
        G = int(codes.max()) + 1
        s = np.bincount(codes, weights=psi, minlength=G)
    var = float(np.sum(s * s)) / (n * J) ** 2
    if G > 1:
        var *= G / (G - 1)
    return float(np.sqrt(var)), G


def plr_inference(u, v, cell=None, block=None, alpha=0.05):
    """Point estimate with HC, cell-clustered and block-clustered SEs."""
    theta = plr_theta(u, v)
    out = {"theta": theta}
    if not np.isfinite(theta):
        return {**out, "se_hc": np.nan, "se_cell": np.nan, "se_block": np.nan,
                "G_cell": 0, "G_block": 0}
    out["se_hc"], _ = clustered_se(u, v, theta, None)
    if cell is not None:
        out["se_cell"], out["G_cell"] = clustered_se(u, v, theta, cell)
    if block is not None:
        out["se_block"], out["G_block"] = clustered_se(u, v, theta, block)
    return out


def aggregate_repeats(thetas, ses):
    """Median aggregation over repeated cross-fitting partitions."""
    th = np.asarray(thetas, float)
    se = np.asarray(ses, float)
    ok = np.isfinite(th) & np.isfinite(se)
    if not ok.any():
        return np.nan, np.nan
    th, se = th[ok], se[ok]
    med = float(np.median(th))
    se_med = float(np.sqrt(np.median(se ** 2 + (th - med) ** 2)))
    return med, se_med


def t_interval(theta, se, G, alpha=0.05):
    if not (np.isfinite(theta) and np.isfinite(se)) or G is None or G < 2:
        return np.nan, np.nan, np.nan
    q = stats.t.ppf(1 - alpha / 2, df=G - 1)
    p = float(2 * stats.t.sf(abs(theta / se), df=G - 1)) if se > 0 else np.nan
    return theta - q * se, theta + q * se, p


def wild_cluster_bootstrap_p(u, v, clusters, B=1999, seed=0, weights="auto"):
    """
    Wild cluster bootstrap-t p-value for H0: theta = 0 with the null imposed
    (restricted residuals equal u under theta = 0). Rademacher weights, or
    Webb six-point weights when there are fewer than 12 clusters. Works on
    cluster sums only, so thousands of draws cost milliseconds.
    """
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    codes = _codes(clusters)
    G = int(codes.max()) + 1
    n = len(u)
    A = np.bincount(codes, weights=u * v, minlength=G)      # sum v*u per cluster
    Bg = np.bincount(codes, weights=v * v, minlength=G)     # sum v^2 per cluster
    T = float(Bg.sum())
    J = T / n
    corr = G / (G - 1) if G > 1 else 1.0

    def tstat(a_vec):
        th = a_vec.sum(axis=-1) / T
        s = a_vec - th[..., None] * Bg
        se = np.sqrt((s * s).sum(axis=-1) / (n * J) ** 2 * corr)
        return th / np.where(se > 0, se, np.nan)

    t_obs = float(tstat(A[None, :])[0])
    rng = np.random.default_rng(seed)
    if weights == "webb" or (weights == "auto" and G < 12):
        vals = np.array([-np.sqrt(1.5), -1, -np.sqrt(0.5), np.sqrt(0.5), 1, np.sqrt(1.5)])
        W = rng.choice(vals, size=(B, G))
    else:
        W = rng.choice([-1.0, 1.0], size=(B, G))
    t_b = tstat(A[None, :] * W)
    p = float((1 + np.sum(np.abs(t_b) >= abs(t_obs))) / (B + 1))
    return p, t_obs, G


def permutation_null(u, v_or_t, groups=None, B=1000, seed=0, center=True):
    """
    Final-stage permutation placebo: the treatment is permuted (within
    `groups`, e.g. seasons) against fixed outcome residuals, centred within
    group, and theta is recomputed. With an unrelated treatment the
    treatment model can only learn the group means, so this reproduces a
    full-refit permutation at a fraction of the cost and allows B in the
    thousands. Returns the array of placebo estimates.
    """
    u = np.asarray(u, float)
    x = np.asarray(v_or_t, float)
    rng = np.random.default_rng(seed)
    if groups is None:
        groups = np.zeros(len(u), int)
    groups = _codes(groups)
    idx_by_g = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    out = np.empty(B)
    for b in range(B):
        xp = np.empty_like(x)
        for idx in idx_by_g:
            perm = x[rng.permutation(idx)]
            xp[idx] = perm - perm.mean() if center else perm
        out[b] = plr_theta(u, xp)
    return out


def effect_scales(theta, lo, hi, T, v, Y):
    """
    Express theta for realistic changes in the treatment:
        per_unit       one unit of the proxy (0 -> 1 for the binary proxy)
        per_sd         one standard deviation of the proxy
        per_iqr        its interquartile range
        per_resid_sd   one SD of the residual treatment variation that
                       identifies theta (what is left after adjustment)
        std_*          the same, in SD units of the outcome
    """
    T = np.asarray(T, float)
    Y = np.asarray(Y, float)
    sd_t = float(np.nanstd(T))
    iqr_t = float(np.subtract(*np.nanpercentile(T, [75, 25])))
    sd_v = float(np.nanstd(v))
    sd_y = float(np.nanstd(Y))
    out = {"sd_T": sd_t, "iqr_T": iqr_t, "sd_T_resid": sd_v, "sd_Y": sd_y}
    for name, k in (("per_sd", sd_t), ("per_iqr", iqr_t), ("per_resid_sd", sd_v)):
        out[f"effect_{name}"] = theta * k
        out[f"effect_{name}_lo"] = lo * k
        out[f"effect_{name}_hi"] = hi * k
    out["std_effect_per_sd"] = theta * sd_t / sd_y if sd_y > 0 else np.nan
    out["std_effect_per_resid_sd"] = theta * sd_v / sd_y if sd_y > 0 else np.nan
    return out
