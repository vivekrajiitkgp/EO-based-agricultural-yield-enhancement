"""
dml/proxies.py
--------------
Treatment and outcome proxies of pipeline v2, assembled in Python from the
building blocks exported by stack_v2.py.

Building the proxies here rather than in Earth Engine has two purposes:
every threshold and clipping value can be varied in a sensitivity analysis
without a new export (run_proxy_sensitivity.py), and every definition is a
few lines of NumPy that a reader can check.

Design rule (bands.py): treatment proxies use acquisitions up to
15 February of the season, outcomes use acquisitions from 15 February
onwards, and no Sentinel-2 image enters both. Treatments that need an
optical signal never use the red/near-infrared ratio of the outcome window.

Treatments (v2)
    irrigation_proxy    median NDVI of the pre-season dry summer (Jul to Sep):
                        in the Cyprus summer, green cropland is irrigated
                        cropland. No in-season optical data, no ratio.
                        Variant irr_mode="radar": share of rain-free
                        Sentinel-1 acquisition pairs with
                        a VV increase >= wet_db dB, 1 Jul to 15 Feb
                        (radar and rainfall only, no optical input)
    sowing_onset        days from 1 Oct to the first early-window
                        acquisition with NDVI >= autumn baseline + delta
    cover_crop_proxy    1 if the pre-season summer (Jul to Sep) shows soil
                        cover by radar volume scattering, VH-VV >= -7 dB
                        (residue, stubble or vegetation), independent of
                        the optical irrigation proxy; variant: optical
                        summer NDVI >= threshold
    fertilisation_proxy canopy chlorophyll content index (CCCI) in the
                        tillering window, 1 Jan to 15 Feb: NDRE scaled
                        between the AOI's lower and upper NDRE envelopes at
                        the same NDVI (Fitzgerald et al. 2010), so canopy
                        size is removed by construction; NDVI of the same
                        window is added to the adjustment set
    rotation_proxy      RMS difference between the Oct to Jan monthly NDVI
                        profiles of this season and the previous one

Outcomes (v2)
    peak_evi            maximum EVI, 1 Mar to 1 Jun
    ndvi_integral       trapezoidal integral of monthly NDVI medians over
                        1 Mar to 1 Jul (NDVI x days), linear interpolation
                        between months, constant to the window edges
    greenup_rate        (max monthly NDVI, Mar to May, minus NDVI 15 Feb to 15 Mar)
                        per 30 days, floored at zero

Legacy (v1) proxies are carried in the v2 export as lg_* columns.
"""

from dataclasses import dataclass, asdict, field
import numpy as np
import pandas as pd

from bands import (LATE_MONTHS, LATE_MONTH_MIDDAY, LATE_WINDOW_DAYS,
                   GREENUP_BASE_DAY, EARLY_MONTHS, PREV_EARLY_MONTHS,
                   ONSET_CENSOR_DAY, WETTING_DB_THRESHOLDS, ONSET_DELTAS,
                   LEGACY_TREATMENTS, LEGACY_OUTCOMES)

V2_TREATMENTS = ["irrigation_proxy", "sowing_onset", "cover_crop_proxy",
                 "fertilisation_proxy", "rotation_proxy"]
V2_OUTCOMES = ["peak_evi", "ndvi_integral", "greenup_rate"]
# Built only when named in outcomes= (sensitivity of the integral window)
V2_EXTRA_OUTCOMES = ["ndvi_integral_may"]
BINARY_TREATMENTS = {"cover_crop_proxy"}
MAY_WINDOW_DAYS = 92.0               # 1 March to 31 May

# Covariates added to the adjustment set for one treatment only. For the
# CCCI proxy, NDVI of the same window is held fixed so that the remaining
# variation is chlorophyll per unit canopy, not canopy size. This is
# conservative: any effect of fertilisation that runs through early canopy
# expansion is adjusted away as well.
TREATMENT_EXTRA_X = {"fertilisation_proxy": ["ndvi_fert"]}


@dataclass
class ProxySpec:
    # irrigation
    irr_mode: str = "summer_ndvi"        # summer_ndvi | radar
    wet_db: int = 3
    irr_windows: tuple = ("summer", "early")
    irr_min_pairs: int = 3
    # sowing onset
    onset_delta: float = 0.10
    onset_min_obs: int = 4
    # cover crop
    cover_mode: str = "radar"            # radar | optical | optical_screened
    cover_ndvi: float = 0.25
    cover_vhvv_db: float = -7.0
    cover_irr_screen: float = 0.15       # summer wetting share above which a cell is screened out
    # fertilisation (CCCI)
    ccci_q: tuple = (0.05, 0.95)
    ccci_bin: float = 0.05
    ccci_min_bin_n: int = 30
    ccci_ndvi_range: tuple = (0.15, 0.95)
    ccci_clip: bool = True
    ccci_min_obs: int = 1
    fert_condition_on_ndvi: bool = True
    # rotation
    rot_min_months: int = 3
    # outcomes
    peak_min_obs: int = 2
    integral_min_months: int = 2
    greenup_per_days: float = 30.0

    def as_dict(self):
        return asdict(self)

    def label(self):
        d = asdict(self)
        base = asdict(ProxySpec())
        diff = {k: v for k, v in d.items() if v != base[k]}
        return "default" if not diff else ";".join(f"{k}={v}" for k, v in diff.items())


# ---------------------------------------------------------------------------
# Treatments
# ---------------------------------------------------------------------------

def irrigation_proxy(df, spec):
    if spec.irr_mode == "summer_ndvi":
        return df["ndvi_summer"].astype(float)
    if spec.irr_mode == "radar":
        return irrigation_frequency(df, spec)
    raise ValueError(f"unknown irr_mode {spec.irr_mode!r}")


def irrigation_frequency(df, spec):
    if spec.wet_db not in WETTING_DB_THRESHOLDS:
        raise ValueError(f"wet_db must be one of {WETTING_DB_THRESHOLDS}")
    ev = sum(df[f"s1w{spec.wet_db}_{w}"].astype(float) for w in spec.irr_windows)
    va = sum(df[f"s1v_{w}"].astype(float) for w in spec.irr_windows)
    out = ev / va.where(va >= spec.irr_min_pairs)
    return out.astype(float)


def summer_wetting_share(df, spec):
    va = df["s1v_summer"].astype(float)
    return (df[f"s1w{spec.wet_db}_summer"] / va.where(va >= spec.irr_min_pairs)).astype(float)


def sowing_onset(df, spec):
    if spec.onset_delta not in ONSET_DELTAS:
        raise ValueError(f"onset_delta must be one of {ONSET_DELTAS}")
    col = f"onset_d{int(round(spec.onset_delta * 100)):02d}"
    v = df[col].astype(float).copy()
    bad = (df["n_early"] < spec.onset_min_obs) | df["onset_base"].isna()
    v[bad] = np.nan
    return v.clip(0, ONSET_CENSOR_DAY)


def cover_crop(df, spec):
    if spec.cover_mode == "radar":
        x = df["vhvv_summer"].astype(float)
        out = (x >= spec.cover_vhvv_db).astype(float)
        out[x.isna()] = np.nan
        return out
    x = df["ndvi_summer"].astype(float)
    out = (x >= spec.cover_ndvi).astype(float)
    out[x.isna()] = np.nan
    if spec.cover_mode == "optical_screened":
        share = summer_wetting_share(df, spec)
        out[share >= spec.cover_irr_screen] = 0.0
    elif spec.cover_mode != "optical":
        raise ValueError(f"unknown cover_mode {spec.cover_mode!r}")
    return out


def ccci(ndvi, ndre, q=(0.05, 0.95), bin_w=0.05, min_n=30,
         ndvi_range=(0.15, 0.95), clip=True):
    """
    Canopy chlorophyll content index (Fitzgerald et al. 2010):
        CCCI = (NDRE - NDRE_min(NDVI)) / (NDRE_max(NDVI) - NDRE_min(NDVI))
    The lower and upper NDRE envelopes are straight lines in NDVI, fitted
    (count-weighted) to the q[0] and q[1] quantiles of NDRE within NDVI bins
    of width bin_w over the analysis sample. Returns (values, params).
    """
    ndvi = np.asarray(ndvi, float)
    ndre = np.asarray(ndre, float)
    ok = (np.isfinite(ndvi) & np.isfinite(ndre)
          & (ndvi >= ndvi_range[0]) & (ndvi <= ndvi_range[1]))
    b = np.floor(ndvi[ok] / bin_w).astype(int)
    centres, lo, hi, w = [], [], [], []
    for k in np.unique(b):
        sel = b == k
        n = int(sel.sum())
        if n < min_n:
            continue
        centres.append((k + 0.5) * bin_w)
        lo.append(np.quantile(ndre[ok][sel], q[0]))
        hi.append(np.quantile(ndre[ok][sel], q[1]))
        w.append(n)
    if len(centres) < 3:
        raise ValueError("CCCI: fewer than 3 populated NDVI bins; "
                         "lower ccci_min_bin_n or check the sample.")
    centres, lo, hi, w = map(np.asarray, (centres, lo, hi, w))
    a_lo, b_lo = _wls_line(centres, lo, w)
    a_hi, b_hi = _wls_line(centres, hi, w)
    lo_v = a_lo + b_lo * ndvi
    hi_v = a_hi + b_hi * ndvi
    span = hi_v - lo_v
    with np.errstate(invalid="ignore", divide="ignore"):
        c = (ndre - lo_v) / np.where(span > 1e-6, span, np.nan)
    c[~(np.isfinite(ndvi) & np.isfinite(ndre))] = np.nan
    if clip:
        c = np.clip(c, 0.0, 1.0)
    params = {"lo_intercept": a_lo, "lo_slope": b_lo,
              "hi_intercept": a_hi, "hi_slope": b_hi,
              "n_bins": int(len(centres)), "n_fit": int(ok.sum()),
              "share_clipped": float(np.mean((c <= 0) | (c >= 1))) if clip else np.nan}
    return c, params


def _wls_line(x, y, w):
    W = np.sqrt(w)
    A = np.column_stack([np.ones_like(x), x]) * W[:, None]
    coef, *_ = np.linalg.lstsq(A, y * W, rcond=None)
    return float(coef[0]), float(coef[1])


def rotation_rms(df, spec):
    cur = np.column_stack([df[f"ndvi_m{m:02d}"].astype(float) for m in EARLY_MONTHS])
    prev = np.column_stack([df[f"pndvi_m{m:02d}"].astype(float) for m in PREV_EARLY_MONTHS])
    d2 = (cur - prev) ** 2
    n = np.isfinite(d2).sum(axis=1)
    with np.errstate(invalid="ignore"):
        out = np.sqrt(np.nansum(d2, axis=1) / np.where(n > 0, n, np.nan))
    out[n < spec.rot_min_months] = np.nan
    return pd.Series(out, index=df.index)


# ---------------------------------------------------------------------------
# Outcomes
# ---------------------------------------------------------------------------

def peak_evi(df, spec):
    v = df["evi_peak"].astype(float).copy()
    v[df["n_peak"] < spec.peak_min_obs] = np.nan
    return v


def _interp_rows(V, t):
    """Fill NaNs along rows by linear interpolation in t (constant beyond ends)."""
    V = np.asarray(V, float)
    n, k = V.shape
    out = V.copy()
    valid = np.isfinite(V)
    ar = np.arange(k)
    prev = np.maximum.accumulate(np.where(valid, ar, -1), axis=1)
    nxt = np.minimum.accumulate(np.where(valid, ar, k)[:, ::-1], axis=1)[:, ::-1]
    rows = np.arange(n)
    for j in range(k):
        miss = ~valid[:, j]
        p, q = prev[:, j], nxt[:, j]
        both = miss & (p >= 0) & (q < k)
        if both.any():
            pp, qq, rr = p[both], q[both], rows[both]
            vp, vq = V[rr, pp], V[rr, qq]
            out[rr, j] = vp + (vq - vp) * (t[j] - t[pp]) / (t[qq] - t[pp])
        only_p = miss & (p >= 0) & (q >= k)
        out[only_p, j] = V[rows[only_p], p[only_p]]
        only_q = miss & (p < 0) & (q < k)
        out[only_q, j] = V[rows[only_q], q[only_q]]
    return out


def ndvi_integral(df, spec, months=None, window_days=None, min_months=None):
    """
    Trapezoidal integral of the monthly NDVI medians. Default: March to June
    over the 122 days from 1 March to 30 June. months=[3, 4, 5] with
    window_days=92 closes the window on 31 May, the last day of the peak EVI
    window, so that no June (post-harvest) observation enters. min_months
    is the smallest number of monthly medians required (default: from spec).
    """
    months = months or LATE_MONTHS
    window_days = LATE_WINDOW_DAYS if window_days is None else float(window_days)
    t = np.array([LATE_MONTH_MIDDAY[m] for m in months])
    V = np.column_stack([df[f"ndvi_m{m:02d}"].astype(float) for m in months])
    n_ok = np.isfinite(V).sum(axis=1)
    F = _interp_rows(V, t)
    x = np.concatenate([[0.0], t, [window_days]])
    Y = np.column_stack([F[:, 0], F, F[:, -1]])
    trapz = getattr(np, "trapezoid", None) or np.trapz
    val = trapz(Y, x, axis=1)
    val[n_ok < (spec.integral_min_months if min_months is None else min_months)] = np.nan
    return pd.Series(val, index=df.index)


def greenup_rate(df, spec):
    months = [3, 4, 5]
    V = np.column_stack([df[f"ndvi_m{m:02d}"].astype(float) for m in months])
    t = np.array([LATE_MONTH_MIDDAY[m] for m in months])
    has = np.isfinite(V).any(axis=1)
    Vf = np.where(np.isfinite(V), V, -np.inf)
    j = np.argmax(Vf, axis=1)
    peak = V[np.arange(len(V)), j]
    dt = t[j] - GREENUP_BASE_DAY
    base = df["ndvi_gb"].astype(float).values
    with np.errstate(invalid="ignore"):
        rate = np.maximum(0.0, peak - base) / dt * spec.greenup_per_days
    rate[~has | ~np.isfinite(base)] = np.nan
    return pd.Series(rate, index=df.index)


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------

def build_v2(df, spec=None, extra_outcomes=()):
    """
    Return (T, Y, info): treatment and outcome DataFrames with the v2
    definitions, and a dict with the CCCI envelope and missingness counts.
    """
    spec = spec or ProxySpec()
    T = pd.DataFrame(index=df.index)
    T["irrigation_proxy"] = irrigation_proxy(df, spec)
    T["sowing_onset"] = sowing_onset(df, spec)
    T["cover_crop_proxy"] = cover_crop(df, spec)
    c, params = ccci(df["ndvi_fert"].values, df["ndre_fert"].values,
                     q=spec.ccci_q, bin_w=spec.ccci_bin, min_n=spec.ccci_min_bin_n,
                     ndvi_range=spec.ccci_ndvi_range, clip=spec.ccci_clip)
    c = pd.Series(c, index=df.index)
    c[df["n_fert"] < spec.ccci_min_obs] = np.nan
    T["fertilisation_proxy"] = c
    T["rotation_proxy"] = rotation_rms(df, spec)

    Y = pd.DataFrame(index=df.index)
    Y["peak_evi"] = peak_evi(df, spec)
    Y["ndvi_integral"] = ndvi_integral(df, spec)
    Y["greenup_rate"] = greenup_rate(df, spec)
    if "ndvi_integral_may" in extra_outcomes:
        # one month fewer than the March to June integral requires, so that
        # both outcomes are defined on exactly the same records
        Y["ndvi_integral_may"] = ndvi_integral(
            df, spec, months=[3, 4, 5], window_days=MAY_WINDOW_DAYS,
            min_months=max(1, spec.integral_min_months - 1))

    info = {"spec": spec.as_dict(), "ccci_envelope": params,
            "onset_censored_share": float(np.mean(T["sowing_onset"] >= ONSET_CENSOR_DAY)),
            "missing_share": {**{k: float(T[k].isna().mean()) for k in T},
                              **{k: float(Y[k].isna().mean()) for k in Y}}}
    return T, Y, info


def build_legacy(df):
    """v1 proxies from the lg_* columns of a v2 table, or from a v1 table."""
    T = pd.DataFrame(index=df.index)
    Y = pd.DataFrame(index=df.index)
    for c in LEGACY_TREATMENTS:
        T[c] = df[f"lg_{c}"] if f"lg_{c}" in df else df[c]
    for c in LEGACY_OUTCOMES:
        Y[c] = df[f"lg_{c}"] if f"lg_{c}" in df else df[c]
    return T.astype(float), Y.astype(float), {"spec": "legacy"}


# ---------------------------------------------------------------------------
# Provenance table (which data and window feed each proxy)
# ---------------------------------------------------------------------------

PROXY_WINDOWS_V2 = [
    # name, role, sensor / product, bands, window, enters X too?
    ("irrigation_proxy", "treatment", "Sentinel-2 (radar variant: Sentinel-1 + CHIRPS)",
     "NDVI (radar variant: VV wetting, rainfall)", "1 Jul to 1 Oct (radar variant: 1 Jul to 15 Feb)", "no"),
    ("sowing_onset", "treatment", "Sentinel-2", "NDVI (B8, B4)",
     "1 Sep to 15 Feb", "no"),
    ("cover_crop_proxy", "treatment", "Sentinel-1 (optical variant: Sentinel-2)",
     "VH minus VV (optical: NDVI)", "1 Jul to 1 Oct", "no"),
    ("fertilisation_proxy", "treatment", "Sentinel-2", "NDRE (B8A, B5) given NDVI",
     "1 Jan to 15 Feb", "NDVI of the same window"),
    ("rotation_proxy", "treatment", "Sentinel-2", "NDVI (B8, B4)",
     "1 Oct to 1 Feb, this and previous season", "no"),
    ("peak_evi", "outcome", "Sentinel-2", "EVI (B8, B4, B2)", "1 Mar to 1 Jun", "-"),
    ("ndvi_integral", "outcome", "Sentinel-2", "NDVI (B8, B4)", "1 Mar to 1 Jul", "-"),
    ("greenup_rate", "outcome", "Sentinel-2", "NDVI (B8, B4)", "15 Feb to 1 Jun", "-"),
    ("pre_* harmonics", "adjustment", "Sentinel-2 + Sentinel-1", "7 series x 6 coef.",
     "1 Jul (Y-1) - 1 Jul (Y)", "-"),
]

PROXY_WINDOWS_LEGACY = [
    ("irrigation_proxy", "treatment", "Sentinel-2 + Sentinel-1", "NDVI ratio, VH",
     "Jun to Sep and the whole season (Oct to Jun)", "no"),
    ("sowing_doy", "treatment", "harmonics", "NDVI cos1, sin1", "2020-2023", "yes (exact function)"),
    ("cover_crop_proxy", "treatment", "Sentinel-2 + irrigation proxy", "NDVI",
     "Jul to Sep, plus the irrigation proxy", "no"),
    ("fertilisation_proxy", "treatment", "Sentinel-2 + harmonics", "NDVI peak, NDVI c1",
     "Feb to May and 2020-2023", "half (c1)"),
    ("rotation_proxy", "treatment", "Sentinel-2", "peak NDVI", "Feb to May of all three seasons", "no"),
    ("peak_evi", "outcome", "Sentinel-2", "EVI", "Feb to May", "-"),
    ("ndvi_integral", "outcome", "Sentinel-2", "NDVI", "Oct to Jun", "-"),
    ("greenup_rate", "outcome", "harmonics", "NDVI cos1, sin1, c0", "2020-2023", "-"),
]


def proxy_windows_table(spec_name="v2"):
    rows = PROXY_WINDOWS_V2 if spec_name == "v2" else PROXY_WINDOWS_LEGACY
    return pd.DataFrame(rows, columns=["variable", "role", "source", "bands",
                                       "window", "shared_with_adjustment_set"])
