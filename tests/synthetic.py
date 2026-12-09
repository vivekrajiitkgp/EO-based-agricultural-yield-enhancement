"""
Synthetic data for the offline tests. Nothing here resembles real results.

make_panel(): a ParcelData-like panel with a KNOWN effect theta, spatially
autocorrelated confounding and repeated seasons, to check that the v2
estimator recovers theta and that block-clustered intervals cover it.

make_v2_table(): a fake v2 export table (all bands.V2_BANDS columns plus
pixel coordinates and season) for smoke tests of proxies, sample
construction and run_dml.py.
"""

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from bands import V2_BANDS, ONSET_CENSOR_DAY


def _field(rng, ny, nx, sigma):
    f = gaussian_filter(rng.standard_normal((ny, nx)), sigma)
    return (f - f.mean()) / f.std()


def _grid(ny, nx, lon0=32.40, lat0=34.70, step_m=100.0):
    dlat = step_m / 110_574.0
    dlon = step_m / (111_320.0 * np.cos(np.radians(lat0)))
    jj, ii = np.meshgrid(np.arange(nx), np.arange(ny))
    return lon0 + jj * dlon, lat0 + ii * dlat, jj * step_m, ii * step_m


def make_panel(ny=40, nx=50, seasons=(2020, 2021, 2022), theta=0.5, seed=1,
               sigma=6.0):
    """
    Y = theta T + g(X) + e, T = m(X) + v, with spatially autocorrelated
    confounders observed (with negligible noise) in X and spatially
    autocorrelated noise in T and Y, so that theta is identified and
    record-level standard errors are too small.
    Returns a ParcelData from dml.data.
    """
    from dml.data import ParcelData
    rng = np.random.default_rng(seed)
    lon, lat, px, py = _grid(ny, nx)
    U = _field(rng, ny, nx, sigma)
    S = _field(rng, ny, nx, sigma / 2)
    rows = []
    for k, s in enumerate(seasons):
        W = _field(rng, ny, nx, sigma * 2) * 0.3 + 0.2 * k
        x1 = U + 0.02 * rng.standard_normal((ny, nx))
        x2 = S + 0.02 * rng.standard_normal((ny, nx))
        x3 = W
        noise_t = _field(rng, ny, nx, 2.0) * 0.6 + 0.4 * rng.standard_normal((ny, nx))
        T = 0.8 * np.tanh(U) + 0.4 * S * W + noise_t
        e = _field(rng, ny, nx, 3.0) * 0.5 + 0.5 * rng.standard_normal((ny, nx))
        Y = theta * T + np.sin(U) + 0.5 * S ** 2 + 0.3 * W + e
        rows.append(pd.DataFrame({
            "longitude": lon.ravel(), "latitude": lat.ravel(),
            "pixel_x": px.ravel(), "pixel_y": py.ravel(), "season_year": s,
            "x1": x1.ravel(), "x2": x2.ravel(), "x3": x3.ravel(),
            "T": T.ravel(), "Y": Y.ravel()}))
    df = pd.concat(rows, ignore_index=True)
    cell = pd.Series(pd.MultiIndex.from_arrays([df.pixel_x.values, df.pixel_y.values])
                     .factorize()[0], index=df.index)
    X = df[["x1", "x2", "x3"]].copy()
    for s in seasons[1:]:
        X[f"season_{s}"] = (df["season_year"] == s).astype(float)
    return ParcelData(X=X, T=df[["T"]].rename(columns={"T": "treat"}),
                      Y=df[["Y"]].rename(columns={"Y": "out"}),
                      coords=df[["longitude", "latitude"]], meta=df[["season_year"]],
                      df_raw=df, cell_id=cell,
                      x_groups={"a": ["x1"], "b": ["x2"], "c": ["x3"],
                                "season": [f"season_{s}" for s in seasons[1:]]},
                      extra_x={}, leads=None, spec="synthetic", x_spec="synthetic",
                      binary=[])


def make_v2_table(ny=24, nx=30, seasons=(2020, 2021, 2022), seed=2):
    rng = np.random.default_rng(seed)
    lon, lat, px, py = _grid(ny, nx)
    U = _field(rng, ny, nx, 4.0)          # productivity
    Wt = _field(rng, ny, nx, 4.0)         # water access
    sea = (np.arange(nx)[None, :] + np.arange(ny)[:, None]) < 6   # a corner of sea
    out = []
    prev_early = None
    for k, s in enumerate(seasons):
        d = {}
        n = ny * nx
        for b in V2_BANDS:
            d[b] = rng.normal(0, 1, n)
        F = np.clip(0.5 + 0.2 * U.ravel() + 0.25 * rng.standard_normal(n), 0, 1)
        amp = 0.35 + 0.1 * U.ravel() + 0.15 * F + 0.05 * rng.standard_normal(n)
        base = 0.15 + 0.02 * rng.standard_normal(n)
        months = [10, 11, 12, 1, 2, 3, 4, 5, 6]
        peak_pos = 5 + (rng.random(n) < 0.3)
        for j, m in enumerate(months):
            d[f"ndvi_m{m:02d}"] = base + amp * np.exp(-0.5 * ((j - peak_pos) / 1.6) ** 2) \
                + 0.02 * rng.standard_normal(n)
        early = np.column_stack([d[f"ndvi_m{m:02d}"] for m in (10, 11, 12, 1)])
        pe = early + 0.05 * rng.standard_normal(early.shape) if prev_early is None else prev_early
        for j, m in enumerate((10, 11, 12, 1)):
            d[f"pndvi_m{m:02d}"] = pe[:, j]
        prev_early = early
        d["ndvi_gb"] = (d["ndvi_m02"] + d["ndvi_m03"]) / 2
        d["ndvi_fert"] = d["ndvi_m01"] * 0.5 + d["ndvi_m02"] * 0.5
        d["ndre_fert"] = 0.05 + 0.55 * d["ndvi_fert"] + 0.12 * F + 0.02 * rng.standard_normal(n)
        d["evi_peak"] = 0.8 * (base + amp) + 0.03 * rng.standard_normal(n)
        d["n_peak"] = rng.integers(3, 12, n).astype(float)
        d["n_late"] = rng.integers(5, 15, n).astype(float)
        d["n_fert"] = rng.integers(1, 6, n).astype(float)
        d["n_early"] = rng.integers(6, 20, n).astype(float)
        d["onset_base"] = base - 0.02
        for dd in ("05", "10", "15"):
            d[f"onset_d{dd}"] = np.clip(40 + 20 * rng.standard_normal(n) + int(dd), 0, ONSET_CENSOR_DAY)
        d["ndvi_summer"] = 0.15 + 0.1 * (Wt.ravel() > 0.8) + 0.05 * rng.standard_normal(n)
        d["vhvv_summer"] = -10 + 2.5 * (Wt.ravel() > 0.8) + rng.standard_normal(n)
        for w in ("summer", "early"):
            nv = rng.integers(6, 15, n).astype(float)
            d[f"s1v_{w}"] = nv
            p = np.clip(0.05 + 0.3 * (Wt.ravel() > 0.5), 0, 1)
            w2 = rng.binomial(nv.astype(int), np.clip(p * 1.5, 0, 1))
            w3 = np.minimum(w2, rng.binomial(nv.astype(int), p))
            w4 = np.minimum(w3, rng.binomial(nv.astype(int), p * 0.5))
            d[f"s1w2_{w}"], d[f"s1w3_{w}"], d[f"s1w4_{w}"] = w2, w3, w4
        for c in ("lc_tree", "lc_shrub", "lc_grass", "lc_built", "lc_bare", "lc_wetland"):
            d[c] = np.abs(rng.normal(0, 0.05, n))
        d["lc_crop"] = np.clip(0.75 + 0.2 * rng.standard_normal(n), 0, 1)
        d["lc_water"] = sea.ravel().astype(float)
        d["lc_crop"][sea.ravel()] = 0
        d["wc_tempcrops"] = np.clip(d["lc_crop"] + 0.1 * rng.standard_normal(n), 0, 1)
        d["wc_wintercereals"] = d["wc_tempcrops"] * 0.6
        d["wc_irrigation"] = (Wt.ravel() > 0.7).astype(float)
        d["jrc_water"] = d["lc_water"]
        for c in ("prcp_summer", "prcp_early", "prcp_late"):
            d[c] = 50 + 10 * k + rng.normal(0, 2, n)
        d["longitude"], d["latitude"] = lon.ravel(), lat.ravel()
        d["lg_peak_evi"] = d["evi_peak"]
        d["lg_ndvi_integral"] = 200 + 50 * amp
        d["lg_greenup_rate"] = np.abs(rng.normal(1, 0.2, n))
        d["lg_irrigation_proxy"] = np.clip(0.5 + 0.2 * Wt.ravel(), 0, 1)
        d["lg_sowing_doy"] = rng.uniform(1, 365, n)
        d["lg_cover_crop_proxy"] = (rng.random(n) < 0.3).astype(float)
        d["lg_fertilisation_proxy"] = np.clip(0.3 + 0.1 * F, 0, 1)
        d["lg_rotation_proxy"] = np.abs(rng.normal(0.1, 0.03, n))
        df = pd.DataFrame(d)
        df["pixel_x"], df["pixel_y"] = px.ravel(), py.ravel()
        df["season_year"] = s
        # sprinkle missing values in a few covariates
        miss = rng.random(n) < 0.02
        df.loc[miss, "pre_NDVI_c0"] = np.nan
        df.loc[rng.random(n) < 0.01, "ndvi_m04"] = np.nan
        out.append(df)
    return pd.concat(out, ignore_index=True)
