"""
dml/data.py
-----------
Data loading and preprocessing for the DML causal inference stage.

Loads the parcel-level CSV exported by the GEE pipeline and prepares
a clean feature matrix ready for nuisance model fitting.

Responsibilities:
    - Load exported CSV(s) from Google Drive or local path
    - Separate band groups into feature matrix X, treatments T, outcomes Y
    - Apply standard scaling to continuous features
    - Encode binary treatments as {0, 1}
    - Attach spatial coordinates for cross-fitting fold assignment
    - Basic data quality checks (missingness, range, duplicates)

Output:
    A named tuple ParcelData with fields:
        X        — pd.DataFrame  confounders / adjustment set
        T        — pd.DataFrame  treatment proxies (one column per treatment)
        Y        — pd.DataFrame  outcome variables (one column per outcome)
        coords   — pd.DataFrame  longitude, latitude
        meta     — pd.DataFrame  parcel ID and season year
        df_raw   — pd.DataFrame  full unmodified dataframe

Usage:
    from dml.data import load_parcel_data

    data = load_parcel_data("cyprus_agri_parcels_2021_v1.csv")
    print(data.X.shape, data.T.shape, data.Y.shape)
"""

import pandas as pd
import numpy as np
from pathlib import Path
from collections import namedtuple
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Band group definitions
# — must match band names produced by stack.py
# ---------------------------------------------------------------------------

TREATMENT_COLS = [
    "irrigation_proxy",
    "sowing_doy",
    "cover_crop_proxy",
    "fertilisation_proxy",
    "rotation_proxy",
]

OUTCOME_COLS = [
    "peak_evi",
    "ndvi_integral",
    "greenup_rate",
]

COORD_COLS = ["longitude", "latitude"]

SOIL_COLS = ["bdod", "cec", "clay", "sand", "soc", "phh2o"]

TERRAIN_COLS = ["elevation", "slope", "aspect"]

# Harmonic coefficient columns are identified by suffix pattern
HARMONIC_SUFFIXES = ["_c0", "_c1", "_cos1", "_sin1", "_cos2", "_sin2"]

# Columns to exclude from the confounder matrix X
EXCLUDE_FROM_X = TREATMENT_COLS + OUTCOME_COLS + COORD_COLS + [
    "system:index", ".geo", "season_year", "parcel_id",
]


# ---------------------------------------------------------------------------
# Named tuple for clean return type
# ---------------------------------------------------------------------------

ParcelData = namedtuple("ParcelData", ["X", "T", "Y", "coords", "meta", "df_raw"])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _identify_harmonic_cols(df):
    """Return all columns whose name ends with a harmonic coefficient suffix."""
    return [c for c in df.columns
            if any(c.endswith(s) for s in HARMONIC_SUFFIXES)]


def _check_data_quality(df, verbose=True):
    """
    Run basic quality checks and report issues.
    Does not raise — reports warnings only so the pipeline continues.
    """
    issues = []

    # Missingness
    miss_frac = df.isnull().mean()
    high_miss = miss_frac[miss_frac > 0.05]
    if not high_miss.empty:
        issues.append(f"High missingness (>5%) in: {list(high_miss.index)}")

    # Duplicate rows
    n_dupes = df.duplicated().sum()
    if n_dupes > 0:
        issues.append(f"{n_dupes} duplicate rows detected.")

    # Treatment range checks
    for col in ["irrigation_proxy", "cover_crop_proxy", "fertilisation_proxy"]:
        if col in df.columns:
            if df[col].min() < 0 or df[col].max() > 1:
                issues.append(f"{col} outside [0, 1]: "
                               f"[{df[col].min():.3f}, {df[col].max():.3f}]")

    if df["sowing_doy"].between(1, 365).mean() < 0.95:
        issues.append("sowing_doy: >5% of values outside [1, 365]")

    if verbose:
        if issues:
            print("[data] Quality warnings:")
            for iss in issues:
                print(f"       - {iss}")
        else:
            print("[data] Quality checks passed.")

    return issues


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def load_parcel_data(
    csv_path,
    season_year=None,
    scale_X=True,
    drop_missing=True,
    verbose=True,
):
    """
    Load and preprocess the parcel-level covariate CSV.

    Parameters
    ----------
    csv_path : str or Path
        Path to the CSV file exported by the GEE pipeline.
        Can also be a list of paths to merge multiple seasons.
    season_year : int, optional
        If provided, filters to a single season. Use when loading
        a multi-season CSV.
    scale_X : bool
        If True, applies StandardScaler to continuous confounder
        columns. Default True.
    drop_missing : bool
        If True, drops rows with any missing values after column
        selection. Default True.
    verbose : bool
        Print progress and quality check results. Default True.

    Returns
    -------
    ParcelData
        Named tuple with X, T, Y, coords, meta, df_raw.
    """
    # --- Load ---
    if isinstance(csv_path, (list, tuple)):
        df = pd.concat([pd.read_csv(p) for p in csv_path], ignore_index=True)
    else:
        df = pd.read_csv(csv_path)

    if verbose:
        print(f"[data] Loaded {len(df):,} parcels, {df.shape[1]} columns.")

    df_raw = df.copy()

    # --- Filter season ---
    if season_year is not None and "season_year" in df.columns:
        df = df[df["season_year"] == season_year].copy()
        if verbose:
            print(f"[data] Filtered to season {season_year}: {len(df):,} parcels.")

    # --- Quality checks ---
    _check_data_quality(df, verbose=verbose)

    # --- Selective missingness handling ---
    # Outcome and treatment columns are essential: drop any row where these
    # are missing, since causal estimation is impossible without them.
    # Confounder columns (harmonics, soil, terrain) are imputed with the
    # column median, preserving pixels with partial satellite coverage.
    # This makes the pipeline robust for AOIs with spatially variable
    # cloud cover, sparse vegetation, or missing soil data tiles.
    if drop_missing:
        before = len(df)

        # Identify essential vs imputable columns
        essential_cols = OUTCOME_COLS + TREATMENT_COLS
        essential_cols = [c for c in essential_cols if c in df.columns]
        imputable_cols  = [c for c in df.columns
                           if c not in essential_cols + ["pixel_y", "pixel_x"]]

        # Drop rows where any essential column is missing
        df = df.dropna(subset=essential_cols)
        dropped_essential = before - len(df)
        if verbose and dropped_essential > 0:
            print(f"[data] Dropped {dropped_essential:,} rows with missing "
                  f"outcome or treatment values.")

        # Impute remaining missing values in confounder columns with column median
        impute_before = df[imputable_cols].isnull().sum().sum()
        if impute_before > 0:
            df[imputable_cols] = df[imputable_cols].fillna(
                df[imputable_cols].median()
            )
            if verbose:
                n_cols_imputed = (df[imputable_cols].isnull().sum() == 0).sum()
                print(f"[data] Imputed {impute_before:,} missing confounder "
                      f"values with column medians.")

    # --- Identify harmonic columns ---
    harmonic_cols = _identify_harmonic_cols(df)

    # --- Build confounder matrix X ---
    # X = harmonics + soil + terrain
    # Coordinates are kept separate (used for cross-fitting folds, not as confounders)
    x_cols = harmonic_cols + SOIL_COLS + TERRAIN_COLS
    x_cols = [c for c in x_cols if c in df.columns]
    X = df[x_cols].copy()

    if scale_X:
        scaler = StandardScaler()
        X = pd.DataFrame(
            scaler.fit_transform(X),
            columns=X.columns,
            index=X.index,
        )
        if verbose:
            print(f"[data] Confounder matrix X scaled: {X.shape}")

    # --- Treatment matrix T ---
    t_cols = [c for c in TREATMENT_COLS if c in df.columns]
    T = df[t_cols].copy()

    # Ensure binary treatments are integer {0, 1}
    for col in ["cover_crop_proxy"]:
        if col in T.columns:
            T[col] = T[col].round().astype(int)

    if verbose:
        print(f"[data] Treatment matrix T: {T.shape}  {list(T.columns)}")

    # --- Outcome matrix Y ---
    y_cols = [c for c in OUTCOME_COLS if c in df.columns]
    Y = df[y_cols].copy()

    if verbose:
        print(f"[data] Outcome matrix Y:   {Y.shape}  {list(Y.columns)}")

    # --- Spatial coordinates ---
    coord_cols = [c for c in COORD_COLS if c in df.columns]
    coords = df[coord_cols].copy()

    # --- Metadata ---
    meta_cols = [c for c in ["parcel_id", "season_year", "system:index"]
                 if c in df.columns]
    meta = df[meta_cols].copy() if meta_cols else pd.DataFrame(index=df.index)

    if verbose:
        print(f"\n[data] Summary:")
        print(f"       Confounders X : {X.shape[1]} columns")
        print(f"       Treatments  T : {T.shape[1]} columns")
        print(f"       Outcomes    Y : {Y.shape[1]} columns")
        print(f"       Parcels       : {len(X):,}")

    return ParcelData(
        X=X, T=T, Y=Y,
        coords=coords,
        meta=meta,
        df_raw=df_raw,
    )


# ---------------------------------------------------------------------------
# Multi-season loader
# ---------------------------------------------------------------------------

def load_all_seasons(data_dir, seasons=None, **kwargs):
    """
    Load and concatenate parcel CSVs for all available seasons.

    Parameters
    ----------
    data_dir : str or Path
        Directory containing exported CSV files.
    seasons : list of int, optional
        Season years to load. Loads all found CSVs if None.
    **kwargs
        Passed through to load_parcel_data().

    Returns
    -------
    ParcelData
        Combined data across all seasons.
    """
    data_dir = Path(data_dir)
    pattern  = "cyprus_agri_parcels_*_v*.csv"
    files    = sorted(data_dir.glob(pattern))

    if seasons:
        files = [f for f in files
                 if any(str(yr) in f.name for yr in seasons)]

    if not files:
        raise FileNotFoundError(
            f"No parcel CSV files found in {data_dir} matching {pattern}"
        )

    print(f"[data] Found {len(files)} CSV file(s): {[f.name for f in files]}")
    return load_parcel_data(files, **kwargs)


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m dml.data <path_to_parcel_csv>")
        sys.exit(1)

    data = load_parcel_data(sys.argv[1], verbose=True)

    print("\nFirst 3 rows of X:")
    print(data.X.head(3).to_string())
    print("\nFirst 3 rows of T:")
    print(data.T.head(3).to_string())
    print("\nFirst 3 rows of Y:")
    print(data.Y.head(3).to_string())
