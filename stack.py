"""
stack.py
--------
Covariate stack assembly for the Cyprus Agricultural Causal ML Pipeline.

Merges all upstream layers into a single per-pixel, per-season feature
matrix ready for DML nuisance model fitting:

    Harmonics coefficients  — 42 bands (7 inputs × 6 coefficients)
                              primary phenological confounders
    Treatment proxies       —  5 bands (irrigation, sowing, cover,
                               fertilisation, rotation)
    Outcome variables       —  3 bands (peak_evi, ndvi_integral, greenup_rate)
    Soil properties         —  6 bands (bdod, cec, clay, sand, soc, phh2o)
    Terrain                 —  3 bands (elevation, slope, aspect)
                              from SRTM 30m — captures topographic
                              confounding on yield and irrigation access
    Spatial coordinates     —  2 bands (longitude, latitude)
                              needed for geographic cross-fitting folds

All layers are reprojected to a common CRS and scale before stacking.
The output is a single ee.Image per season exported as a GeoTIFF raster
stack, and optionally sampled at LPIS parcel centroids for CSV export.

Usage:
    import ee
    from stack import build_full_stack

    ee.Initialize(project="enfield-eos")
    stack = build_full_stack(season_year=2021)
    print(stack.bandNames().getInfo())
"""

import ee
from config import SEASONS, EPSG


# ---------------------------------------------------------------------------
# Terrain layer (SRTM)
# ---------------------------------------------------------------------------

def _build_terrain(aoi):
    """
    Load SRTM 30m DEM and derive slope and aspect.
    Reproject to target CRS and scale.

    Terrain confounds both treatment assignment (irrigation infrastructure
    follows valley floors) and yield outcomes (slope affects drainage,
    sun exposure, and erosion).

    Returns
    -------
    ee.Image
        Three-band image: elevation (m), slope (degrees), aspect (degrees).
    """
    dem = ee.Image("USGS/SRTMGL1_003").clip(aoi)

    terrain = ee.Terrain.products(dem)

    elevation = terrain.select("elevation")
    slope     = terrain.select("slope")
    aspect    = terrain.select("aspect")

    return ee.Image.cat([elevation, slope, aspect])


# ---------------------------------------------------------------------------
# Spatial coordinate bands
# ---------------------------------------------------------------------------

def _build_coordinates(aoi):
    """
    Add longitude and latitude as explicit image bands.

    These are required for geographic cross-fitting — the DML stage
    uses spatial coordinates to define out-of-partition folds, ensuring
    that nuisance model residuals are computed on held-out spatial blocks
    rather than the same pixels used for fitting.

    Returns
    -------
    ee.Image
        Two-band image: longitude, latitude (degrees, WGS84).
    """
    coords = ee.Image.pixelLonLat().clip(aoi)
    return coords.select(["longitude", "latitude"])


# ---------------------------------------------------------------------------
# Common reprojection
# ---------------------------------------------------------------------------

def _reproject(img, scale=None, crs=None):
    """
    Reproject an image to the target CRS and scale.
    Used to harmonise layers with different native resolutions
    (S2: 10m, SoilGrids: 250m, SRTM: 30m) before stacking.
    """
    if scale is None: scale = 500
    crs   = crs   or EPSG
    return img.reproject(crs=crs, scale=scale)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def build_full_stack(
    s2,
    s1,
    rainfall,
    coef_img,
    soil_img,
    season_year,
    aoi=None,
    scale_m=500,
    include_modis=False,
):
    """
    Assemble the full DML covariate stack for one growing season.

    Parameters
    ----------
    s2 : ee.ImageCollection
        Output of ingest.sentinel2.build_s2_collection().
    s1 : ee.ImageCollection
        Output of ingest.sentinel1.build_s1_collection().
    rainfall : ee.ImageCollection
        Output of ingest.rainfall.build_rainfall_collection().
    coef_img : ee.Image
        Output of harmonics.fit_harmonics().
    soil_img : ee.Image
        Output of ingest.soil.build_soil_stack().
    season_year : int
        Target year key from config.SEASONS (e.g. 2021).
    aoi : ee.Geometry, optional
        Defaults to config.AOI.
    include_modis : bool
        If True, appends MODIS NPP to outcome bands. Default False.

    Returns
    -------
    ee.Image
        Full covariate stack image. Band groups (in order):
            harmonics     : {band}_c0 … {band}_sin2  (42 bands)
            treatment     : irrigation_proxy … rotation_proxy (5 bands)
            outcome       : peak_evi, ndvi_integral, greenup_rate (3 bands)
            soil          : bdod, cec, clay, sand, soc, phh2o (6 bands)
            terrain       : elevation, slope, aspect (3 bands)
            coordinates   : longitude, latitude (2 bands)
        Total: 61 bands per pixel per season.
    """
    from treatment import build_treatment_stack
    from outcome import build_outcome_stack

    if aoi is None: raise ValueError("aoi must be provided — pass cfg.aoi")
    cfg_scale_m = scale_m

    # --- Build each layer ---
    treatment_img = build_treatment_stack(s2, s1, coef_img, season_year, aoi,
                                          scale=scale_m)
    outcome_img   = build_outcome_stack(s2, coef_img, season_year, aoi, include_modis)
    terrain_img   = _build_terrain(aoi)
    coords_img    = _build_coordinates(aoi)

    # --- Reproject all layers to common grid ---
    # Harmonics and treatment/outcome are already at SCALE_M via GEE ops
    # Soil (250m) and terrain (30m) need explicit reprojection
    soil_repr    = _reproject(soil_img,    scale=cfg_scale_m)
    terrain_repr = _reproject(terrain_img, scale=cfg_scale_m)

    # --- Stack all layers ---
    full_stack = (ee.Image.cat([
                    coef_img,        # 42 bands — harmonics
                    treatment_img,   #  5 bands — treatment proxies
                    outcome_img,     #  3 bands — outcome variables
                    soil_repr,       #  6 bands — soil properties
                    terrain_repr,    #  3 bands — terrain
                    coords_img,      #  2 bands — spatial coordinates
                 ])
                 .clip(aoi)
                 .set("season_year", season_year)
                 .set("pipeline_version", "1.0"))

    return full_stack


# ---------------------------------------------------------------------------
# LPIS parcel sampling
# ---------------------------------------------------------------------------

def sample_at_parcels(stack_img, lpis_fc, scale=None):
    """
    Sample the covariate stack at LPIS (Land Parcel Identification System)
    parcel centroids, producing a FeatureCollection suitable for CSV export.

    Each feature in the output carries all stack bands as properties,
    plus the original LPIS parcel attributes (crop type, area, etc.).
    This is the primary input format for the Python-side DML fitting.

    Parameters
    ----------
    stack_img : ee.Image
        Output of build_full_stack().
    lpis_fc : ee.FeatureCollection
        LPIS parcel polygons or centroids. Must be loaded separately
        (typically as a GEE asset uploaded from national LPIS data).
    scale : int, optional
        Sampling scale in metres. Defaults to config.SCALE_M.

    Returns
    -------
    ee.FeatureCollection
        One feature per parcel with all covariate bands as properties.
    """
    if scale is None: scale = 500

    sampled = stack_img.sampleRegions(
        collection=lpis_fc,
        scale=scale,
        geometries=True,
        tileScale=4,    # helps avoid GEE memory limits on large collections
    )

    return sampled


# ---------------------------------------------------------------------------
# Band inventory helper
# ---------------------------------------------------------------------------

def print_band_inventory(stack_img):
    """
    Print a grouped summary of all bands in the stack.
    Useful for verifying the stack before export.
    """
    bands = stack_img.bandNames().getInfo()
    total = len(bands)

    groups = {
        "Harmonics"   : [b for b in bands if any(
                            b.endswith(s) for s in
                            ["_c0","_c1","_cos1","_sin1","_cos2","_sin2"])],
        "Treatment"   : [b for b in bands if "proxy" in b or b == "sowing_doy"],
        "Outcome"     : [b for b in bands if b in
                            ["peak_evi","ndvi_integral","greenup_rate","modis_npp"]],
        "Soil"        : [b for b in bands if b in
                            ["bdod","cec","clay","sand","soc","phh2o"]],
        "Terrain"     : [b for b in bands if b in
                            ["elevation","slope","aspect"]],
        "Coordinates" : [b for b in bands if b in
                            ["longitude","latitude"]],
    }

    print(f"\nCovariate stack — {total} bands total")
    print("-" * 40)
    for group, blist in groups.items():
        print(f"  {group:14s} : {len(blist):3d} bands")
    print("-" * 40)


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ee.Initialize(project="enfield-eos")

    from ingest.sentinel2 import build_s2_collection
    from ingest.sentinel1 import build_s1_collection
    from ingest.rainfall  import build_rainfall_collection
    from ingest.soil      import build_soil_stack
    from harmonics        import fit_harmonics

    print("Building input collections...")
    s2       = build_s2_collection()
    s1       = build_s1_collection()
    rainfall = build_rainfall_collection()
    soil     = build_soil_stack()

    print("Fitting harmonics...")
    s2_s1_merged = s2.select(["NDVI","EVI","NDWI","LSWI"]).merge(
                   s1.select(["VV","VH","VV_VH_ratio"]))
    coef = fit_harmonics(s2_s1_merged)

    print("Building full stack for 2021...")
    stack = build_full_stack(s2, s1, rainfall, coef, soil, season_year=2021)

    print_band_inventory(stack)
