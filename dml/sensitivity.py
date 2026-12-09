"""
dml/sensitivity.py
------------------
Sensitivity to unmeasured confounding for the partially linear estimate.

Omitted-variable bias (Cinelli and Hazlett 2020; Chernozhukov et al., Long
Story Short). For a latent confounder Z that explains a share R2_TZ of the
residual treatment variation (given X) and a share R2_YZ of the residual
outcome variation (given T and X), the bias of theta is bounded by

    |bias| <= (sd(eps) / sd(v)) * sqrt(R2_YZ * R2_TZ / (1 - R2_TZ)),

where v is the treatment residual and eps = u - theta v the outcome residual.

Robustness value RV_q: the common strength R2_YZ = R2_TZ = r that would
move theta by 100 q percent. With a = q |theta| sd(v) / sd(eps),

    r = (sqrt(a^4 + 4 a^2) - a^2) / 2.

RV_{q,alpha}: the strength that would make the confidence interval reach
the value (1 - q) theta, obtained with a = (q |theta| - z * se) sd(v) / sd(eps)
(and 0 when this is negative). se is the block-clustered standard error, so
spatial dependence is carried into the robustness value.

Benchmarks: for each observed covariate group k, its partial R2 with the
treatment and with the outcome is measured by refitting the nuisance
models without the group,

    R2_T,k = 1 - var(v_full) / var(v_without_k)
    R2_Y,k = 1 - var(eps_full) / var(eps_without_k),

and the bias bound for "a confounder as strong as group k" uses
R2_TZ = R2_T,k / (1 - R2_T,k) and R2_YZ = R2_Y,k / (1 - R2_Y,k)
(the simplified benchmark of Cinelli and Hazlett 2020, sec. 6.1, which
treats Z as orthogonal to the observed covariates).

E-value (VanderWeele and Ding 2017) for a one-SD change of the treatment,
d = |theta| SD(T) / SD(Y), RR = exp(0.91 d), E = RR + sqrt(RR (RR - 1)),
kept as a secondary, familiar summary.
"""

import numpy as np
import pandas as pd
from scipy import stats


def _r_from_a(a):
    a = max(float(a), 0.0)
    a2 = a * a
    return float((np.sqrt(a2 * a2 + 4 * a2) - a2) / 2.0)


def robustness_values(theta, u, v, se, q=1.0, alpha=0.05, df=None):
    v = np.asarray(v, float)
    eps = np.asarray(u, float) - theta * v
    sd_e, sd_v = float(np.std(eps)), float(np.std(v))
    if not (np.isfinite(theta) and sd_e > 0 and sd_v > 0):
        return {"rv_q": np.nan, "rv_q_alpha": np.nan, "sd_eps": sd_e, "sd_v": sd_v}
    z = stats.t.ppf(1 - alpha / 2, df) if df else stats.norm.ppf(1 - alpha / 2)
    a = q * abs(theta) * sd_v / sd_e
    a_alpha = (q * abs(theta) - z * se) * sd_v / sd_e if np.isfinite(se) else np.nan
    return {"rv_q": _r_from_a(a),
            "rv_q_alpha": _r_from_a(a_alpha) if np.isfinite(a_alpha) else np.nan,
            "sd_eps": sd_e, "sd_v": sd_v, "partial_f": a / q if q else np.nan}


def bias_bound(sd_eps, sd_v, r2_yz, r2_tz):
    r2_tz = min(max(r2_tz, 0.0), 0.999999)
    r2_yz = min(max(r2_yz, 0.0), 1.0)
    return float(sd_eps / sd_v * np.sqrt(r2_yz * r2_tz / (1 - r2_tz)))


def benchmark_rows(theta, se, df, u_full, v_full, short_fits, z=1.96):
    """
    short_fits : {group: (u_short, v_short)} residuals without the group.
    Returns one row per group with partial R2s, the bias bound for a
    confounder as strong as the group, and the adjusted interval.
    """
    v_full = np.asarray(v_full, float)
    eps_full = np.asarray(u_full, float) - theta * v_full
    sd_e, sd_v = float(np.std(eps_full)), float(np.std(v_full))
    rows = []
    q = stats.t.ppf(0.975, df) if df else z
    for g, (u_s, v_s) in short_fits.items():
        v_s = np.asarray(v_s, float)
        th_s = float(np.sum(np.asarray(u_s) * v_s) / max(np.sum(v_s * v_s), 1e-12))
        eps_s = np.asarray(u_s, float) - th_s * v_s
        r2_t = max(0.0, 1 - np.var(v_full) / max(np.var(v_s), 1e-18))
        r2_y = max(0.0, 1 - np.var(eps_full) / max(np.var(eps_s), 1e-18))
        r2_tz = r2_t / (1 - r2_t) if r2_t < 1 else np.inf
        r2_yz = r2_y / (1 - r2_y) if r2_y < 1 else np.inf
        b = bias_bound(sd_e, sd_v, min(r2_yz, 1.0), min(r2_tz, 0.999999))
        lo, hi = theta - b - q * se, theta + b + q * se
        rows.append({"group": g, "theta_without_group": th_s,
                     "partial_r2_T": r2_t, "partial_r2_Y": r2_y,
                     "bias_bound_1x": b,
                     "adj_ci_low_1x": lo, "adj_ci_high_1x": hi,
                     "adj_excludes_zero_1x": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows)


def evalue_row(theta, ci_low, ci_high, sd_t, sd_y):
    if not (np.isfinite(theta) and sd_t > 1e-12 and sd_y > 1e-12):
        return {"d": np.nan, "evalue": np.nan, "evalue_ci": np.nan}
    scale = sd_t / sd_y
    d = abs(theta) * scale
    rr = np.exp(0.91 * d)
    ev = rr + np.sqrt(rr * (rr - 1))
    if ci_low <= 0.0 <= ci_high:
        ev_ci = 1.0
    else:
        near = ci_low if theta > 0 else ci_high
        rr_ci = np.exp(0.91 * abs(near) * scale)
        ev_ci = rr_ci + np.sqrt(rr_ci * (rr_ci - 1))
    return {"d": float(d), "evalue": float(ev), "evalue_ci": float(ev_ci)}
