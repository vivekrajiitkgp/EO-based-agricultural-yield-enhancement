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

_FIELDS = ["X", "T", "Y", "coords", "meta", "df_raw",
           "cell_id", "x_groups", "extra_x", "leads",
           "flow", "missingness", "imputation", "proxy_info",
           "spec", "x_spec", "binary"]
ParcelData = namedtuple("ParcelData", _FIELDS, defaults=(None,) * 11)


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
                     crop_source="max", max_tree=None):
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
        outcomes of the spec are kept.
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
        T, Y, info = P.build_v2(df, proxy_spec)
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
    cell_id = make_cell_id(df)
    leads = leads_all.loc[df.index]

    # --- adjustment set -------------------------------------------------
    seasons = sorted(int(s) for s in df["season_year"].unique())
    if x_spec == "v2" and len(seasons) > 1:
        dummies = pd.DataFrame({f"season_{s}": (df["season_year"] == s).astype(float)
                                for s in seasons[1:]}, index=df.index)
        df = pd.concat([df, dummies], axis=1)
    groups = _x_groups(df, x_spec, seasons)
    x_cols = [c for g in groups.values() for c in g]
    extra_cols = sorted({c for v in extra.values() for c in v})
    X = df[x_cols + [c for c in extra_cols if c not in x_cols]].astype(float)

    miss = missingness_report(X, df["season_year"])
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
                      x_spec=x_spec, binary=binary)


def base_x_columns(data):
    """Adjustment-set columns shared by all treatments (no extras)."""
    extra = {c for v in (data.extra_x or {}).values() for c in v}
    return [c for c in data.X.columns if c not in extra]


def x_columns_for(data, treatment):
    base = base_x_columns(data)
    return base + [c for c in (data.extra_x or {}).get(treatment, [])
                   if c in data.X.columns]
