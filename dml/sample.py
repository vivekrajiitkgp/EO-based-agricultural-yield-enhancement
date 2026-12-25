"""
dml/sample.py
-------------
Analysis-sample construction for pipeline v2, written so that every
restriction and every imputed value is documented in the output folder:

    sample_flow.csv     rows and unique cells after each step, by season
    missingness.csv     share of missing values per adjustment variable,
                        by season, before imputation
    imputation.csv      how many values were filled by the spatial rule and
                        how many by the global median

Steps (defaults in parentheses)
    1. rows with coordinates
    2. not water (WorldCover water fraction < 0.5)
    3. cropland (max of WorldCover cropland and WorldCereal temporary-crop
       fractions >= min_cropland, 0.5)
    4. treatment and outcome proxies available
    5. optional row cap (AGRI_MAX_ROWS), sampling whole cells so that the
       seasons of a cell stay together

Imputation of adjustment variables: for each season, a missing value is
replaced by the median of the k nearest cells (k = 8, same season, by
geographic distance) that have the variable; if none lies within
max_km, the season median is used. A missingness indicator per variable
group is added to X when the group has any missing value.
"""

import numpy as np
import pandas as pd

from bands import V2_BANDS


def make_cell_id(df):
    """Integer id per grid cell, stable across seasons."""
    if {"pixel_x", "pixel_y"} <= set(df.columns):
        kx, ky = df["pixel_x"].round(1), df["pixel_y"].round(1)
    else:
        kx, ky = df["longitude"].round(6), df["latitude"].round(6)
    codes = pd.MultiIndex.from_arrays([kx.values, ky.values]).factorize()[0]
    return pd.Series(codes, index=df.index, name="cell_id")


def _flow_row(step, df, cell_id, season_col="season_year"):
    row = {"step": step, "rows": int(len(df)),
           "unique_cells": int(cell_id.loc[df.index].nunique()) if len(df) else 0}
    if season_col in df:
        for s, n in df[season_col].value_counts().sort_index().items():
            row[f"rows_{int(s)}"] = int(n)
    return row


def restrict_sample(df, T, Y, min_cropland=0.5, max_water=0.5,
                    max_rows=None, seed=42, verbose=True,
                    crop_source="max", max_tree=None):
    """
    Apply the documented restriction steps. Returns (df, T, Y, flow_df).
    For a legacy (v1) table without land-cover bands, steps 2-3 are skipped
    and recorded as such.
    """
    cell_id = make_cell_id(df)
    flow = [_flow_row("exported rows with coordinates", df, cell_id)]

    keep = df["longitude"].notna() & df["latitude"].notna()
    df = df[keep]

    if "lc_water" in df:
        df = df[~(df["lc_water"] >= max_water)]
        flow.append(_flow_row(f"water fraction < {max_water}", df, cell_id))
        if crop_source == "wintercereals":
            # cereal mask: WorldCereal winter-cereal fraction
            crop = df["wc_wintercereals"].astype(float).fillna(0)
            label = f"WorldCereal winter-cereal fraction >= {min_cropland}"
        elif crop_source == "worldcereal":
            # annual (temporary) crops only: excludes orchards, vineyards, olives
            crop = df["wc_tempcrops"].astype(float).fillna(0)
            label = f"WorldCereal temporary-crop fraction >= {min_cropland}"
        elif crop_source == "worldcover":
            # WorldCover 2020 only: no use of the 2021 WorldCereal map
            crop = df["lc_crop"].astype(float).fillna(0)
            label = f"WorldCover cropland fraction >= {min_cropland}"
        else:
            crop = np.fmax(df["lc_crop"].astype(float).fillna(0),
                           df["wc_tempcrops"].astype(float).fillna(0))
            label = f"cropland fraction >= {min_cropland}"
        if min_cropland and min_cropland > 0:
            df = df[crop.loc[df.index] >= min_cropland]
        flow.append(_flow_row(label, df, cell_id))
        if max_tree is not None and "lc_tree" in df:
            df = df[df["lc_tree"].astype(float).fillna(0) < max_tree]
            flow.append(_flow_row(f"WorldCover tree fraction < {max_tree}", df, cell_id))
    else:
        flow.append({"step": "land-cover restriction not available (v1 table)",
                     "rows": int(len(df)), "unique_cells": int(cell_id.loc[df.index].nunique())})

    T, Y = T.loc[df.index], Y.loc[df.index]
    ok = T.notna().all(axis=1) & Y.notna().all(axis=1)
    if verbose:
        miss_t = T.isna().mean().round(3).to_dict()
        miss_y = Y.isna().mean().round(3).to_dict()
        print(f"[sample] missing share before the proxy filter: {miss_t} {miss_y}")
    df, T, Y = df[ok], T[ok], Y[ok]
    flow.append(_flow_row("all treatment and outcome proxies available", df, cell_id))

    if max_rows and len(df) > max_rows:
        cells = cell_id.loc[df.index]
        uniq = cells.unique()
        rng = np.random.default_rng(seed)
        frac = max_rows / len(df)
        pick = set(rng.choice(uniq, size=max(1, int(round(len(uniq) * frac))),
                              replace=False))
        sel = cells.isin(pick).values
        df, T, Y = df[sel], T[sel], Y[sel]
        flow.append(_flow_row(f"cell subsample (max_rows={max_rows}, seed={seed})",
                              df, cell_id))

    flow_df = pd.DataFrame(flow).fillna(0)
    if verbose:
        print("[sample] sample flow:")
        print(flow_df.to_string(index=False))
    return df, T, Y, flow_df


def missingness_report(X, season):
    rows = []
    for c in X.columns:
        r = {"variable": c, "missing_all": float(X[c].isna().mean())}
        for s in sorted(season.unique()):
            r[f"missing_{int(s)}"] = float(X.loc[season == s, c].isna().mean())
        rows.append(r)
    return pd.DataFrame(rows).sort_values("missing_all", ascending=False)


def spatial_impute(X, lon, lat, season, k=8, max_km=5.0):
    """
    Season-wise k-nearest-neighbour median imputation (geographic distance),
    falling back to the season median. Returns (X_filled, log_df).
    """
    from scipy.spatial import cKDTree

    X = X.copy()
    lat0 = float(np.nanmean(lat))
    xm = (np.asarray(lon) - np.nanmean(lon)) * 111.320 * np.cos(np.radians(lat0))
    ym = (np.asarray(lat) - lat0) * 110.574
    xy = np.column_stack([xm, ym])
    season = np.asarray(season)
    log = []
    for c in X.columns:
        col = X[c].values.astype(float)
        miss = ~np.isfinite(col)
        n_miss = int(miss.sum())
        if n_miss == 0:
            continue
        n_knn = n_med = 0
        for s in np.unique(season):
            ins = season == s
            have = ins & ~miss
            need = ins & miss
            if not need.any():
                continue
            if have.sum() == 0:
                fill = np.nanmedian(col[~miss]) if (~miss).any() else 0.0
                col[need] = fill
                n_med += int(need.sum())
                continue
            tree = cKDTree(xy[have])
            kk = int(min(k, have.sum()))
            d, idx = tree.query(xy[need], k=kk)
            d = np.atleast_2d(d.T).T if kk == 1 else d
            idx = np.atleast_2d(idx.T).T if kk == 1 else idx
            vals = col[have][idx]
            vals = np.where(d <= max_km, vals, np.nan)
            with np.errstate(all="ignore"):
                med = np.nanmedian(vals, axis=1)
            got = np.isfinite(med)
            tgt = np.where(need)[0]
            col[tgt[got]] = med[got]
            col[tgt[~got]] = np.nanmedian(col[have])
            n_knn += int(got.sum())
            n_med += int((~got).sum())
        X[c] = col
        log.append({"variable": c, "n_missing": n_miss,
                    "filled_knn": n_knn, "filled_median": n_med})
    return X, pd.DataFrame(log, columns=["variable", "n_missing",
                                         "filled_knn", "filled_median"])


def add_leads(df, T, cell_id, season_col="season_year"):
    """
    Lead (next-season) values of each treatment for the future-treatment
    placebo: column lead_<t> holds the proxy of the same cell in season+1,
    NaN when that season is not in the table.
    """
    key = pd.DataFrame({"cell_id": cell_id.values,
                        "season": df[season_col].values}, index=df.index)
    nxt = pd.concat([key, T], axis=1)
    nxt = nxt.assign(season=nxt["season"] - 1).set_index(["cell_id", "season"])
    nxt = nxt[~nxt.index.duplicated(keep="first")]
    idx = pd.MultiIndex.from_arrays([key["cell_id"], key["season"]])
    out = pd.DataFrame(index=df.index)
    for t in T.columns:
        out[f"lead_{t}"] = nxt[t].reindex(idx).values
    return out
