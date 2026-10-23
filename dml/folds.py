"""
dml/folds.py
------------
Geographic cross-fitting fold assignment for the DML stage.

Divides the Cyprus AOI into a regular spatial grid of tiles.
Each tile becomes one fold — nuisance models are fitted on all
parcels outside the tile and predictions are made on parcels inside.

This prevents spatial leakage: nearby parcels share similar
harmonics features, soil, and climate. Standard k-fold CV would
fit and predict on spatially proximate parcels, producing
overoptimistic residuals and underestimated uncertainty.

The tile-based approach follows the geographic cross-fitting
strategy described in the satellite-driven DML literature cited
in the project proposal.

Usage:
    from dml.folds import assign_folds, make_fold_grid

    fold_ids = assign_folds(coords, n_rows=4, n_cols=6)
    # fold_ids: pd.Series of integer fold labels (0 to n_folds-1)
"""

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import box


# ---------------------------------------------------------------------------
# Default grid dimensions for Cyprus
# ---------------------------------------------------------------------------
# Cyprus spans roughly 2.5° lon × 1.3° lat
# A 4×6 grid gives 24 tiles of ~0.42° × 0.43° ≈ 40 × 48 km each
# At ~1 ha median parcel size, each tile holds ~1,500–3,000 parcels

DEFAULT_N_ROWS = 4
DEFAULT_N_COLS = 6


# ---------------------------------------------------------------------------
# Fold assignment
# ---------------------------------------------------------------------------

def assign_folds(coords, n_rows=DEFAULT_N_ROWS, n_cols=DEFAULT_N_COLS):
    """
    Assign each parcel to a spatial fold based on its grid tile.

    Parameters
    ----------
    coords : pd.DataFrame
        Must contain 'longitude' and 'latitude' columns.
    n_rows : int
        Number of grid rows (latitude divisions). Default 4.
    n_cols : int
        Number of grid columns (longitude divisions). Default 6.

    Returns
    -------
    pd.Series
        Integer fold IDs (0 to n_rows*n_cols - 1), same index as coords.
    """
    lon = coords["longitude"].values
    lat = coords["latitude"].values

    lon_min, lon_max = lon.min(), lon.max()
    lat_min, lat_max = lat.min(), lat.max()

    # Assign column and row bin indices
    col_idx = np.floor(
        (lon - lon_min) / (lon_max - lon_min + 1e-9) * n_cols
    ).astype(int).clip(0, n_cols - 1)

    row_idx = np.floor(
        (lat - lat_min) / (lat_max - lat_min + 1e-9) * n_rows
    ).astype(int).clip(0, n_rows - 1)

    # Combine row and column into a single fold ID
    fold_ids = row_idx * n_cols + col_idx

    return pd.Series(fold_ids, index=coords.index, name="fold_id")


# ---------------------------------------------------------------------------
# Grid geometry (for visualisation and QA)
# ---------------------------------------------------------------------------

def make_fold_grid(coords, n_rows=DEFAULT_N_ROWS, n_cols=DEFAULT_N_COLS):
    """
    Build a GeoDataFrame of tile polygons with fold IDs and parcel counts.
    Useful for QA — check that fold sizes are roughly balanced.

    Parameters
    ----------
    coords : pd.DataFrame
        Must contain 'longitude' and 'latitude' columns.
    n_rows : int
    n_cols : int

    Returns
    -------
    gpd.GeoDataFrame
        One row per tile with columns: fold_id, geometry, parcel_count.
    """
    fold_ids = assign_folds(coords, n_rows, n_cols)
    counts   = fold_ids.value_counts().sort_index()

    lon = coords["longitude"].values
    lat = coords["latitude"].values

    lon_min, lon_max = lon.min(), lon.max()
    lat_min, lat_max = lat.min(), lat.max()

    lon_step = (lon_max - lon_min) / n_cols
    lat_step = (lat_max - lat_min) / n_rows

    rows = []
    for row in range(n_rows):
        for col in range(n_cols):
            fid  = row * n_cols + col
            minx = lon_min + col * lon_step
            miny = lat_min + row * lat_step
            maxx = minx + lon_step
            maxy = miny + lat_step
            rows.append({
                "fold_id"      : fid,
                "geometry"     : box(minx, miny, maxx, maxy),
                "parcel_count" : counts.get(fid, 0),
            })

    gdf = gpd.GeoDataFrame(rows, crs="EPSG:4326")
    return gdf


# ---------------------------------------------------------------------------
# Fold balance diagnostics
# ---------------------------------------------------------------------------

def print_fold_summary(coords, n_rows=DEFAULT_N_ROWS, n_cols=DEFAULT_N_COLS):
    """
    Print a summary of parcel counts per fold.
    Flags folds with fewer than 50 parcels as potentially underpowered.
    """
    fold_ids = assign_folds(coords, n_rows, n_cols)
    n_folds  = n_rows * n_cols
    counts   = fold_ids.value_counts().sort_index()

    print(f"\n[folds] Grid: {n_rows} rows × {n_cols} cols = {n_folds} folds")
    print(f"        Total parcels : {len(fold_ids):,}")
    print(f"        Mean per fold : {counts.mean():.0f}")
    print(f"        Min  per fold : {counts.min()}  "
          f"(fold {counts.idxmin()})")
    print(f"        Max  per fold : {counts.max()}  "
          f"(fold {counts.idxmax()})")

    thin_folds = counts[counts < 50]
    if not thin_folds.empty:
        print(f"[folds] Warning: {len(thin_folds)} fold(s) have <50 parcels — "
              f"consider reducing n_rows/n_cols.")

    return fold_ids


# ---------------------------------------------------------------------------
# Cross-fitting iterator
# ---------------------------------------------------------------------------

def spatial_kfold(X, T, Y, coords,
                  n_rows=DEFAULT_N_ROWS, n_cols=DEFAULT_N_COLS):
    """
    Iterator for spatial k-fold cross-fitting.

    For each fold, yields train and test indices such that:
        - test  = parcels inside the current tile
        - train = all other parcels

    Parameters
    ----------
    X : pd.DataFrame — confounders
    T : pd.DataFrame — treatments
    Y : pd.DataFrame — outcomes
    coords : pd.DataFrame — longitude, latitude

    Yields
    ------
    fold_id : int
    train_idx : np.ndarray  integer positions (for .iloc)
    test_idx  : np.ndarray  integer positions (for .iloc)
    """
    fold_ids = assign_folds(coords, n_rows, n_cols)
    positions = np.arange(len(X))

    for fid in sorted(fold_ids.unique()):
        test_mask  = (fold_ids == fid).values
        train_mask = ~test_mask

        train_idx = positions[train_mask]
        test_idx  = positions[test_mask]

        if len(test_idx) == 0:
            continue

        yield fid, train_idx, test_idx


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Simulate a small Cyprus parcel dataset
    rng = np.random.default_rng(42)
    n   = 5000

    fake_coords = pd.DataFrame({
        "longitude": rng.uniform(32.3, 34.6, n),
        "latitude" : rng.uniform(34.6, 35.7, n),
    })

    fold_ids = print_fold_summary(fake_coords)

    grid = make_fold_grid(fake_coords)
    print("\nFold grid (parcel counts):")
    print(grid[["fold_id", "parcel_count"]].to_string(index=False))
