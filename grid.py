"""
grid.py
-------
Uniform grid creation and spatial aggregation for the Agricultural
Causal ML Pipeline.

Creates a regular grid of cells at the user-specified resolution over
the AOI, then aggregates all 10m Sentinel-2, Sentinel-1, and rainfall
pixels within each cell into summary statistics:

    mean, median, stdDev, min, max

This converts the raw 10m pixel time series into a tractable tabular
dataset at the chosen resolution (10m–1000m), suitable for DML fitting.

At 500m resolution each cell aggregates 50×50 = 2,500 S2 pixels.
At 250m each cell aggregates 25×25 = 625 pixels. The median is the
primary statistic used as DML input — it is robust to outliers from
residual cloud contamination and field boundary effects.

The output is an ee.Image with one band per (input band × statistic),
clipped to the AOI and ready for export.

Usage:
    from grid import build_grid_collection

    grid_img = build_grid_collection(s2, s1, rainfall,
                                     aoi=cfg.aoi, scale_m=cfg.scale_m)
"""

import ee
from config import GRID_REDUCERS, ESA_CEREAL_ASSET, ESA_CEREAL_PRODUCT


# ---------------------------------------------------------------------------
# ESA World Cereal mask
# ---------------------------------------------------------------------------

def _cereal_mask(aoi):
    """
    ESA WorldCereal 2021 10 m mask for ESA_CEREAL_PRODUCT.
    Returns a single-band mask image (1 = product present, 0 = other).
    """
    return (ee.ImageCollection(ESA_CEREAL_ASSET)
              .filter(ee.Filter.eq("product", ESA_CEREAL_PRODUCT))
              .filterBounds(aoi)
              .mosaic()
              .select("classification")
              .eq(100)
              .rename("cereal_mask"))


# ---------------------------------------------------------------------------
# Per-band spatial aggregation
# ---------------------------------------------------------------------------

def _aggregate_collection(collection, bands, aoi, scale_m):
    """
    Aggregate an ImageCollection to a spatial grid at scale_m resolution.

    For each band, computes mean, median, stdDev, min, max across all
    time steps and across all pixels within each grid cell.

    Strategy:
        1. Compute temporal median composite (collapses time dimension)
        2. Reduce spatially at scale_m using all GRID_REDUCERS
           (GEE handles this natively via reduceResolution)

    Parameters
    ----------
    collection : ee.ImageCollection
    bands : list of str
    aoi : ee.Geometry
    scale_m : int

    Returns
    -------
    ee.Image
        Multi-band image with bands named {band}_{reducer}.
    """
    # Step 1: Temporal median composite — collapses to single image
    temporal_median = collection.select(bands).median()

    # Step 2: Spatial aggregation via reduceResolution
    # This is GEE's native method for aggregating fine pixels to coarser grid
    reducer = ee.Reducer.mean()
    for r in ["median", "stdDev", "min", "max"]:
        reducer = reducer.combine(
            getattr(ee.Reducer, r)(),
            sharedInputs=True
        )

    aggregated = (temporal_median
                  .reduceResolution(
                      reducer=reducer,
                      maxPixels=65536,   # max pixels per output cell (64×64 safe limit)
                  )
                  .reproject(crs="EPSG:4326", scale=scale_m)
                  .clip(aoi))

    # Rename output bands to {band}_{reducer} format
    input_bands   = bands
    reducer_names = GRID_REDUCERS   # ["mean","median","stdDev","min","max"]
    new_names = [f"{b}_{r}" for b in input_bands for r in reducer_names]

    # GEE names them as {band}_mean, {band}_median, etc. — rename for clarity
    return aggregated.rename(new_names)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def build_grid_collection(
    s2,
    s1,
    rainfall,
    aoi,
    scale_m,
    apply_cereal_mask=True,
):
    """
    Build the full spatially aggregated grid image.

    Parameters
    ----------
    s2 : ee.ImageCollection
        Cloud-masked S2 collection with NDVI, EVI, NDWI, LSWI bands.
    s1 : ee.ImageCollection
        Preprocessed S1 collection with VV, VH, VV_VH_ratio bands.
    rainfall : ee.ImageCollection
        Merged CHIRPS + ERA5 daily collection.
    aoi : ee.Geometry
        Area of interest from RuntimeConfig.
    scale_m : int
        Grid resolution in metres (10–1000).
    apply_cereal_mask : bool
        If True, masks output to ESA World Cereal cropland pixels.

    Returns
    -------
    ee.Image
        Multi-band grid image. Band naming:
        {band}_{reducer} for all input bands and all reducers.
        e.g. NDVI_median, VV_mean, precip_chirps_stdDev, ...
    """
    # --- S2 optical indices ---
    s2_bands = ["NDVI", "EVI", "NDWI", "LSWI"]
    s2_grid  = _aggregate_collection(s2, s2_bands, aoi, scale_m)

    # --- S1 SAR bands ---
    s1_bands = ["VV", "VH", "VV_VH_ratio"]
    s1_grid  = _aggregate_collection(s1, s1_bands, aoi, scale_m)

    # --- Rainfall (CHIRPS primary + ERA5 temperature) ---
    rain_bands = ["precip_chirps", "precip_era5", "temp_max", "temp_min", "pet"]
    rain_grid  = _aggregate_collection(rainfall, rain_bands, aoi, scale_m)

    # --- Stack all grid layers ---
    grid_stack = ee.Image.cat([s2_grid, s1_grid, rain_grid])

    # --- Apply cereal mask ---
    if apply_cereal_mask:
        mask       = _cereal_mask(aoi)
        grid_stack = grid_stack.updateMask(
            mask.reproject(crs="EPSG:4326", scale=scale_m)
        )

    return grid_stack.set("scale_m", scale_m)


# ---------------------------------------------------------------------------
# Grid cell count estimate (printed at runtime for user guidance)
# ---------------------------------------------------------------------------

def estimate_cell_count(aoi, scale_m):
    """
    Estimate the number of grid cells for the given AOI and resolution.
    Uses a fast approximate area calculation — no pixel iteration.

    Returns approximate cell count as a Python int.
    """
    area_m2    = aoi.area(maxError=100).getInfo()
    cell_area  = scale_m ** 2
    n_cells    = int(area_m2 / cell_area)
    return n_cells


def print_grid_summary(aoi, scale_m):
    """Print a human-readable grid summary before submitting GEE tasks."""
    n_cells   = estimate_cell_count(aoi, scale_m)
    px_per_cell = (scale_m // 10) ** 2   # S2 pixels per cell at 10m native

    print(f"\n[grid] Resolution    : {scale_m} m")
    print(f"[grid] S2 px/cell    : {px_per_cell:,}  ({scale_m//10}×{scale_m//10})")
    print(f"[grid] Est. cells    : {n_cells:,}")

    if n_cells > 5_000_000:
        print("[grid] Warning: >5M cells — consider increasing resolution "
              "to 250m or 500m for DML fitting.")
    elif n_cells < 500:
        print("[grid] Warning: <500 cells — consider decreasing resolution "
              "for sufficient DML sample size.")


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import ee
    ee.Initialize(project="enfield-eos")

    from ingest.sentinel2 import build_s2_collection
    from ingest.sentinel1 import build_s1_collection
    from ingest.rainfall  import build_rainfall_collection

    # Paphos test area
    aoi      = ee.Geometry.Rectangle([32.35, 34.68, 32.65, 34.85])
    scale_m  = 500

    print_grid_summary(aoi, scale_m)

    s2       = build_s2_collection(aoi=aoi)
    s1       = build_s1_collection(aoi=aoi)
    rainfall = build_rainfall_collection(aoi=aoi)

    grid = build_grid_collection(s2, s1, rainfall, aoi=aoi, scale_m=scale_m)

    bands = grid.bandNames().getInfo()
    print(f"\nGrid bands ({len(bands)}):")
    for b in bands:
        print(f"  {b}")
