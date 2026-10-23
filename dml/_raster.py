"""
Shared point-to-grid helper for maps and GeoTIFFs.

* Multi-season inputs carry one row per location and season; rows are
  averaged per location (mean over seasons) before gridding.
* Pixel width in longitude is scale_m / (111 320 * cos(lat)).
"""
import numpy as np
import pandas as pd


def points_to_grid(lon, lat, vals, scale_m, decimals=6):
    df = pd.DataFrame({"lon": np.asarray(lon, float),
                       "lat": np.asarray(lat, float),
                       "v": np.asarray(vals, float)})
    df["klon"] = df["lon"].round(decimals)
    df["klat"] = df["lat"].round(decimals)
    agg = df.groupby(["klon", "klat"], as_index=False)["v"].mean()
    lon_u, lat_u, v_u = agg["klon"].values, agg["klat"].values, agg["v"].values

    lon_min, lon_max = float(lon_u.min()), float(lon_u.max())
    lat_min, lat_max = float(lat_u.min()), float(lat_u.max())
    pix_lat = scale_m / 111_320.0
    pix_lon = pix_lat / max(np.cos(np.radians(0.5 * (lat_min + lat_max))), 1e-6)

    n_cols = max(1, int(np.ceil((lon_max - lon_min) / pix_lon)) + 1)
    n_rows = max(1, int(np.ceil((lat_max - lat_min) / pix_lat)) + 1)
    grid = np.full((n_rows, n_cols), np.nan, dtype="float32")
    ci = np.round((lon_u - lon_min) / pix_lon).astype(int).clip(0, n_cols - 1)
    ri = np.round((lat_max - lat_u) / pix_lat).astype(int).clip(0, n_rows - 1)
    grid[ri, ci] = v_u
    bounds = (lon_min, lat_min, lon_max, lat_max)
    return grid, bounds, n_rows, n_cols
