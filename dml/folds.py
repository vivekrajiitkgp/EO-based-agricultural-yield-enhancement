"""
dml/folds.py
------------
Geographic cross-fitting fold assignment for the DML stage.

Divides the Cyprus AOI into a regular spatial grid of tiles.
Each tile becomes one fold: nuisance models are fitted on all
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


# ---------------------------------------------------------------------------
# Default grid dimensions for Cyprus
# ---------------------------------------------------------------------------
# Cyprus spans roughly 2.5° lon × 1.3° lat
# A 4×6 grid gives 24 tiles of ~0.42° × 0.43° ≈ 40 × 48 km each
# At ~1 ha median parcel size, each tile holds ~1,500-3,000 parcels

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
    Useful for QA: check that fold sizes are roughly balanced.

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
    import geopandas as gpd              # lazy: only needed for QA geometry
    from shapely.geometry import box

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
        print(f"[folds] Warning: {len(thin_folds)} fold(s) have <50 parcels: "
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
    X : pd.DataFrame: confounders
    T : pd.DataFrame: treatments
    Y : pd.DataFrame: outcomes
    coords : pd.DataFrame: longitude, latitude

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


# ===========================================================================
# Pipeline v2: square spatial blocks, block-level K-fold assignment repeated
# over several random partitions, optional buffer, and a variogram-based
# block size.
# ===========================================================================

def local_xy_km(lon, lat):
    """Equirectangular projection to km around the sample centre."""
    lon = np.asarray(lon, float)
    lat = np.asarray(lat, float)
    lat0 = float(np.nanmean(lat))
    x = (lon - np.nanmean(lon)) * 111.320 * np.cos(np.radians(lat0))
    y = (lat - lat0) * 110.574
    return x, y


def make_blocks(lon, lat, block_km, origin=(0.0, 0.0)):
    """
    Square blocks of side block_km. Returns (block_id, bi, bj): a compact
    integer id per row and the block's column and row index. `origin` shifts
    the block grid by a fraction of the block side in x and y (0 <= f < 1),
    to check that results do not depend on where the grid starts.
    """
    x, y = local_xy_km(lon, lat)
    ox, oy = (float(f) % 1.0 for f in origin)
    bi = np.floor((x - x.min()) / block_km + ox).astype(int)
    bj = np.floor((y - y.min()) / block_km + oy).astype(int)
    key = bi * 100_000 + bj
    block_id = pd.factorize(key)[0]
    return block_id, bi, bj


def block_fold_assignments(block_id, k=5, n_reps=1, seed=0):
    """
    Assign blocks (not rows) to k folds, independently for each repetition.
    Blocks are put in a random order and cut into k consecutive groups of
    (nearly) equal row counts, so every repetition is a genuinely different
    random partition and fold sizes differ by at most about one block.
    Returns a list of length n_reps with one fold label per row.
    """
    block_id = np.asarray(block_id)
    nb = int(block_id.max()) + 1
    sizes = np.bincount(block_id, minlength=nb).astype(float)
    total = sizes.sum()
    out = []
    for r in range(n_reps):
        rng = np.random.default_rng(seed + 1000 * r)
        order = rng.permutation(nb)
        mid = np.cumsum(sizes[order]) - 0.5 * sizes[order]
        f_sorted = np.minimum((mid / total * k).astype(int), k - 1)
        fold_of_block = np.empty(nb, int)
        fold_of_block[order] = f_sorted
        out.append(fold_of_block[block_id])
    return out


def splits_from_folds(fold, bi=None, bj=None, buffer_blocks=0):
    """
    (train_idx, test_idx) pairs for one fold assignment. With buffer_blocks
    > 0, training rows in blocks within that Chebyshev distance of any test
    block are dropped, so no training cell borders a test cell.
    """
    fold = np.asarray(fold)
    pos = np.arange(len(fold))
    splits = []
    for f in np.unique(fold):
        test = fold == f
        train = ~test
        if buffer_blocks and bi is not None:
            from scipy.ndimage import binary_dilation
            bi_, bj_ = np.asarray(bi), np.asarray(bj)
            grid = np.zeros((bi_.max() + 1, bj_.max() + 1), bool)
            grid[bi_[test], bj_[test]] = True
            size = 2 * int(buffer_blocks) + 1
            near = binary_dilation(grid, structure=np.ones((size, size), bool))[bi_, bj_]
            train &= ~near
        splits.append((pos[train].astype(np.int64), pos[test].astype(np.int64)))
    return splits


def tile_splits(coords, n_rows=DEFAULT_N_ROWS, n_cols=DEFAULT_N_COLS):
    """Legacy leave-one-tile-out splits (the submitted 4 x 6 design)."""
    return [(tr.astype(np.int64), te.astype(np.int64))
            for _, tr, te in spatial_kfold(coords, None, None, coords, n_rows, n_cols)]


# ---------------------------------------------------------------------------
# Variogram and block size
# ---------------------------------------------------------------------------

def empirical_variogram(x_km, y_km, v, max_km=None, n_bins=20, n_pairs=300_000,
                        seed=0):
    """
    Empirical semivariogram from random point pairs. Returns a DataFrame
    with bin centre (km), semivariance and number of pairs.
    """
    x_km, y_km, v = map(lambda a: np.asarray(a, float), (x_km, y_km, v))
    ok = np.isfinite(v)
    x_km, y_km, v = x_km[ok], y_km[ok], v[ok]
    n = len(v)
    rng = np.random.default_rng(seed)
    i = rng.integers(0, n, n_pairs)
    j = rng.integers(0, n, n_pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    d = np.hypot(x_km[i] - x_km[j], y_km[i] - y_km[j])
    if max_km is None:
        ext = max(np.ptp(x_km), np.ptp(y_km))
        max_km = ext / 2.0
    sel = d <= max_km
    d, g = d[sel], 0.5 * (v[i[sel]] - v[j[sel]]) ** 2
    edges = np.linspace(0, max_km, n_bins + 1)
    idx = np.clip(np.digitize(d, edges) - 1, 0, n_bins - 1)
    cnt = np.bincount(idx, minlength=n_bins)
    gam = np.bincount(idx, weights=g, minlength=n_bins) / np.maximum(cnt, 1)
    centre = 0.5 * (edges[:-1] + edges[1:])
    out = pd.DataFrame({"dist_km": centre, "gamma": gam, "n_pairs": cnt})
    return out[out["n_pairs"] > 0].reset_index(drop=True)


def fit_exponential_range(vg):
    """
    Fit gamma(h) = nugget + psill * (1 - exp(-h / a)) and return the
    practical range 3a (km), where 95 % of the sill is reached, together
    with the fitted parameters. Falls back to the first distance at which
    the empirical semivariance reaches 95 % of its plateau.
    """
    from scipy.optimize import curve_fit

    h = vg["dist_km"].values
    g = vg["gamma"].values
    w = np.sqrt(vg["n_pairs"].values)

    def model(h, nug, ps, a):
        return nug + ps * (1 - np.exp(-h / a))
    sill0 = float(np.median(g[-max(3, len(g) // 4):]))
    try:
        p, _ = curve_fit(model, h, g, p0=[min(g) * 0.5, max(sill0 - min(g) * 0.5, 1e-12),
                                          max(h) / 6],
                         sigma=1 / w, bounds=([0, 0, 1e-3], [np.inf, np.inf, 10 * max(h)]),
                         maxfev=20000)
        nug, ps, a = map(float, p)
        rng = 3.0 * a
        method = "exponential fit"
    except Exception:
        nug = ps = a = np.nan
        thr = 0.95 * sill0
        above = np.flatnonzero(g >= thr)
        rng = float(h[above[0]]) if len(above) else float(max(h))
        method = "empirical 95 % of plateau"
    return {"range_km": float(min(rng, max(h))), "nugget": nug, "psill": ps,
            "a_km": a, "method": method}


def choose_block_km(ranges_km, x_km, y_km, k=5, min_blocks_per_fold=4,
                    floor_km=1.0, step_km=0.5, quantile=0.75):
    """
    Block side from the residual autocorrelation ranges of the nuisance
    targets: the `quantile` of the target ranges, rounded up to step_km, at
    least floor_km, and capped so that every fold can receive at least
    `min_blocks_per_fold` blocks. Returns (block_km, note).
    """
    r = np.asarray([v for v in ranges_km if np.isfinite(v)])
    want = float(np.quantile(r, quantile)) if len(r) else floor_km
    want = max(floor_km, np.ceil(want / step_km) * step_km)
    note = f"q{int(quantile*100)} of {len(r)} residual ranges"
    area_side = max(np.ptp(x_km), np.ptp(y_km))
    cap = None
    b = want
    while b > floor_km:
        nb = len(np.unique(np.floor((x_km - x_km.min()) / b) * 1e5
                           + np.floor((y_km - y_km.min()) / b)))
        if nb >= k * min_blocks_per_fold:
            break
        b -= step_km
        cap = b
    if cap is not None and b < want:
        note += (f"; capped from {want:.1f} km to {b:.1f} km so that each of "
                 f"{k} folds receives >= {min_blocks_per_fold} blocks "
                 f"(AOI side {area_side:.1f} km)")
    return float(max(b, floor_km)), note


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
