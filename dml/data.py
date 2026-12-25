"""
dml/data.py
-----------
Load a prepared table (prepare_dml_input.py) and build the estimation data
for pipeline v2.

    spec="v2"      v2 proxies from the building blocks (dml/proxies.py),
                   v2 adjustment set (pre-season harmonics, weather,
                   land-cover composition, soil, terrain, season effects,
                   measurement counts)
    spec="legacy"  the v1 proxies and the v1 adjustment set (full-period
                   harmonics, soil, terrain). On a v2 table these come from
                   the lg_* and fp_* columns, so legacy and v2 can be
                   estimated on the same rows.

x_spec can be set separately ("v2" or "legacy") to separate the effect of
the new adjustment set from the effect of the new proxies.

The v1 loader is kept as dml/data_legacy.py (used by run_dml_legacy.py).
"""

import os
from collections import namedtuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from bands import (PRE_HARMONIC_BANDS, FP_HARMONIC_BANDS, LEGACY_HARMONIC_BANDS,
                   CLIMATE_BANDS, SOIL_BANDS, TERRAIN_BANDS)
from dml import proxies as P
from dml.sample import (make_cell_id, restrict_sample, missingness_report,
                        spatial_impute, add_leads)

LANDCOVER_X = ["lc_tree", "lc_shrub", "lc_grass", "lc_crop", "lc_built",
               "lc_bare", "lc_water", "lc_wetland", "wc_tempcrops",
               "wc_wintercereals"]
MEASUREMENT_X = ["n_peak", "n_late", "n_early", "n_fert"]

# Covariates observed during or derived from the outcome period (15 Feb to
# 30 Jun): late-season weather, observation counts of the outcome windows,
# and the WorldCereal 2021 fractions, whose input year contains the 2021
# outcome window. None is a vegetation index of the outcome window, and no
# phenological covariate is in this list (harmonics end on 30 June BEFORE the
# season). drop_x=OUTCOME_PERIOD_X removes them all.
OUTCOME_PERIOD_X = ["prcp_late", "tmean_late", "tmax_late", "gdd_late", "pet_late",
                    "cwb_late", "n_peak", "n_late", "wc_tempcrops", "wc_wintercereals"]
# Variables from ERA5-Land, the only group with a coastal gap
ERA5_X = ["tmean_early", "tmean_late", "tmax_late", "gdd_early", "gdd_late",
          "pet_early", "pet_late", "cwb_early", "cwb_late", "swvl1_sep"]
CONTROL_PREFIX = "ctl_"

_FIELDS = ["X", "T", "Y", "coords", "meta", "df_raw",
           "cell_id", "x_groups", "extra_x", "leads",
           "flow", "missingness", "imputation", "proxy_info",
           "spec", "x_spec", "binary", "imputed"]
ParcelData = namedtuple("ParcelData", _FIELDS, defaults=(None,) * 12)


def _is_v2_table(df):
    return "lg_peak_evi" in df.columns and "pre_NDVI_c0" in df.columns


def _x_groups(df, x_spec, seasons):
    if x_spec == "legacy":
        harm = (FP_HARMONIC_BANDS if FP_HARMONIC_BANDS[0] in df
                else LEGACY_HARMONIC_BANDS)
        return {"phenology_full_period": [c for c in harm if c in df],
                "soil": [c for c in SOIL_BANDS if c in df],
                "terrain": [c for c in TERRAIN_BANDS if c in df]}
    groups = {
        "phenology_pre_season": [c for c in PRE_HARMONIC_BANDS if c in df],
        "weather": [c for c in CLIMATE_BANDS if c in df],
        "land_cover": [c for c in LANDCOVER_X if c in df],
        "soil": [c for c in SOIL_BANDS if c in df],
        "terrain": [c for c in TERRAIN_BANDS if c in df],
        "measurement": [c for c in MEASUREMENT_X if c in df],
    }
    if len(seasons) > 1:
        groups["season"] = [f"season_{int(s)}" for s in sorted(seasons)[1:]]
    return groups


def load_parcel_data(csv_path, spec="v2", x_spec=None, season_year=None,
                     proxy_spec=None, min_cropland=None, max_water=0.5,
                     scale_X=True, impute="spatial", max_rows=None, seed=42,
                     verbose=True, df=None, outcomes=None,
                     crop_source="max", max_tree=None, exclude_imputed=None,
                     drop_x=None, control_other_treatments=False,
                     sample_query=None):
    """
    Parameters
    ----------
    csv_path : str or Path, or list of them
    spec : "v2" | "legacy"
        Proxy definitions.
    x_spec : "v2" | "legacy" | None
        Adjustment set; defaults to `spec`.
    proxy_spec : dml.proxies.ProxySpec, optional
        Thresholds of the v2 proxies.
    min_cropland : float
        Cropland-fraction restriction (v2 tables only). Default 0.5 for
        spec="v2" and 0.0 for spec="legacy".
    impute : "spatial" | "median"
    max_rows : int, optional
        Whole-cell subsample cap; AGRI_MAX_ROWS is honoured when unset.
    df : DataFrame, optional
        Already-loaded table (used by the sensitivity runner).
    outcomes : list of str, optional
        Keep only these outcome columns. The sample then requires only these
        outcomes to be observed, so an outcome with a seasonal data gap
        (greenup_rate) does not remove rows from the other outcomes. Names
        not defined by the chosen spec are ignored; if none match, all
        outcomes of the spec are kept. "ndvi_integral_may" (1 March to
        31 May) is available on request only.
    exclude_imputed : None | "era5" | "any"
        Drop records whose ERA5-Land covariates ("era5"), or any adjustment
        covariate ("any"), are missing and would be imputed.
    drop_x : list of str, optional
        Columns left out of the adjustment set (e.g. OUTCOME_PERIOD_X).
    control_other_treatments : bool
        Add the other treatment proxies to the adjustment set of each
        treatment (joint adjustment). Several of them are measured after the
        dry season, so for the irrigation proxy they are possible mediators
        and the estimate is a controlled direct association.
    sample_query : str, optional
        pandas query on the input columns applied after the cropland
        restriction (e.g. "wc_wintercereals < 0.5").
    """
    x_spec = x_spec or spec
    if df is None:
        paths = csv_path if isinstance(csv_path, (list, tuple)) else [csv_path]
        df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    else:
        df = df.copy()
    if verbose:
        print(f"[data] Loaded {len(df):,} rows x {df.shape[1]} columns.")
    v2_table = _is_v2_table(df)
    if spec == "v2" and not v2_table:
        raise ValueError("spec='v2' needs a v2 export (lg_* and pre_* columns); "
                         "use spec='legacy' or run_dml_legacy.py for v1 tables.")
    if x_spec == "v2" and not v2_table:
        raise ValueError("x_spec='v2' needs a v2 export.")
    if "season_year" not in df:
        df["season_year"] = 0

    if season_year is not None:
        df = df[df["season_year"] == season_year].copy()

    if min_cropland is None:
        min_cropland = 0.5 if spec == "v2" else 0.0

    if max_rows is None and os.environ.get("AGRI_MAX_ROWS"):
        try:
            max_rows = int(os.environ["AGRI_MAX_ROWS"])
        except ValueError:
            pass

    # --- proxies --------------------------------------------------------
    if spec == "v2":
        extra_y = [o for o in (outcomes or []) if o in P.V2_EXTRA_OUTCOMES]
        T, Y, info = P.build_v2(df, proxy_spec, extra_outcomes=extra_y)
        extra = {k: v for k, v in P.TREATMENT_EXTRA_X.items()
                 if (proxy_spec or P.ProxySpec()).fert_condition_on_ndvi}
        binary = sorted(P.BINARY_TREATMENTS)
    else:
        T, Y, info = P.build_legacy(df)
        extra = {}
        binary = ["cover_crop_proxy"]
    for b in binary:
        if b in T:
            T[b] = T[b].round()
    if outcomes:
        keep_y = [o for o in outcomes if o in Y.columns]
        if keep_y:
            Y = Y[keep_y]
        if verbose:
            print(f"[data] outcomes: {list(Y.columns)}")

    cell_all = make_cell_id(df)
    leads_all = add_leads(df, T, cell_all)

    # --- sample ---------------------------------------------------------
    df, T, Y, flow = restrict_sample(df, T, Y, min_cropland=min_cropland,
                                     max_water=max_water, max_rows=max_rows,
                                     seed=seed, verbose=verbose,
                                     crop_source=crop_source, max_tree=max_tree)
    if sample_query:
        keep = df.eval(sample_query).fillna(False).astype(bool)
        df = df[keep]
        T, Y = T.loc[df.index], Y.loc[df.index]
        flow = _append_flow(flow, f"sample query: {sample_query}", df)
    if exclude_imputed:
        cols = [c for c in _imputable_columns(df, x_spec) if c not in (drop_x or [])]
        if exclude_imputed == "era5":
            cols = [c for c in cols if c in ERA5_X]
        elif exclude_imputed != "any":
            raise ValueError("exclude_imputed must be None, 'era5' or 'any'")
        ok = df[cols].notna().all(axis=1)
        df = df[ok]
        T, Y = T.loc[df.index], Y.loc[df.index]
        flow = _append_flow(flow, f"no imputed covariate ({exclude_imputed})", df)
        if verbose:
            print(f"[data] exclude_imputed={exclude_imputed}: {len(df):,} records kept")
    cell_id = make_cell_id(df)
    leads = leads_all.loc[df.index]

    # --- adjustment set -------------------------------------------------
    seasons = sorted(int(s) for s in df["season_year"].unique())
    if x_spec == "v2" and len(seasons) > 1:
        dummies = pd.DataFrame({f"season_{s}": (df["season_year"] == s).astype(float)
                                for s in seasons[1:]}, index=df.index)
        df = pd.concat([df, dummies], axis=1)
    groups = _x_groups(df, x_spec, seasons)
    if drop_x:
        groups = {g: [c for c in cols if c not in set(drop_x)] for g, cols in groups.items()}
        groups = {g: cols for g, cols in groups.items() if cols}
    if control_other_treatments:
        ctl = pd.DataFrame({CONTROL_PREFIX + t: T[t].astype(float) for t in T}, index=df.index)
        df = pd.concat([df, ctl], axis=1)
        extra = {t: list(extra.get(t, [])) + [CONTROL_PREFIX + o for o in T if o != t]
                 for t in T}
    x_cols = [c for g in groups.values() for c in g]
    extra_cols = sorted({c for v in extra.values() for c in v})
    X = df[x_cols + [c for c in extra_cols if c not in x_cols]].astype(float)

    miss = missingness_report(X, df["season_year"])
    era = [c for c in ERA5_X if c in X]
    imputed = pd.DataFrame({
        "era5": X[era].isna().any(axis=1) if era else False,
        "any": X.isna().any(axis=1)}, index=X.index).astype(bool)
    if impute == "spatial":
        X, imp = spatial_impute(X, df["longitude"].values, df["latitude"].values,
                                df["season_year"].values)
    else:
        imp = pd.DataFrame({"variable": X.columns,
                            "n_missing": X.isna().sum().values,
                            "filled_knn": 0,
                            "filled_median": X.isna().sum().values})
        X = X.fillna(X.median())
    # one missingness indicator per group that had any missing value
    for g, cols in list(groups.items()):
        m = miss.set_index("variable").reindex(cols)["missing_all"].fillna(0)
        if (m > 0).any() and g != "season":
            name = f"miss_{g}"
            ind = df[cols].isna().any(axis=1).astype(float)
            if ind.std() > 0:
                X[name] = ind.values
                groups.setdefault("missing_indicators", []).append(name)

    if scale_X:
        X = pd.DataFrame(StandardScaler().fit_transform(X), columns=X.columns,
                         index=X.index)

    coords = df[["longitude", "latitude"]].copy()
    meta = df[["season_year"]].copy()
    if verbose:
        n_cells = int(cell_id.nunique())
        print(f"[data] spec={spec} x_spec={x_spec}  rows={len(df):,}  "
              f"unique cells={n_cells:,}  seasons={seasons}")
        print(f"[data] X: {X.shape[1]} columns in groups "
              + ", ".join(f"{g}={len(c)}" for g, c in groups.items()))
        if extra:
            print(f"[data] treatment-specific covariates: {extra}")

    return ParcelData(X=X, T=T, Y=Y, coords=coords, meta=meta, df_raw=df,
                      cell_id=cell_id, x_groups=groups, extra_x=extra,
                      leads=leads, flow=flow, missingness=miss,
                      imputation=imp, proxy_info=info, spec=spec,
                      x_spec=x_spec, binary=binary, imputed=imputed)


def _append_flow(flow, step, df):
    row = {"step": step, "rows": int(len(df)),
           "unique_cells": int(make_cell_id(df).nunique()) if len(df) else 0}
    if "season_year" in df:
        for s, n in df["season_year"].value_counts().sort_index().items():
            row[f"rows_{int(s)}"] = int(n)
    return pd.concat([flow, pd.DataFrame([row])], ignore_index=True).fillna(0)


def _imputable_columns(df, x_spec):
    return [c for g in _x_groups(df, x_spec, [0]).values() for c in g if c in df]


def base_x_columns(data):
    """Adjustment-set columns shared by all treatments (no extras)."""
    extra = {c for v in (data.extra_x or {}).values() for c in v}
    return [c for c in data.X.columns if c not in extra]


def x_columns_for(data, treatment):
    base = base_x_columns(data)
    return base + [c for c in (data.extra_x or {}).get(treatment, [])
                   if c in data.X.columns]
