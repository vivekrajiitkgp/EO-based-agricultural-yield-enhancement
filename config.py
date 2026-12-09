"""
config.py
---------
Central configuration for the EO-Based Agricultural Causal ML Pipeline.

This pipeline is designed as a generalised, transferable framework
in line with the ENFIELD proposal's objective of reusability across
EU Member States and regions. AOI and spatial resolution are not
hardcoded: they are runtime parameters supplied interactively by
the user at pipeline startup (see run_pipeline.py).

This file contains only static constants that do not change between
runs: band definitions, harmonic parameters, season windows, cloud
masking thresholds, and export settings.

Runtime parameters (AOI, scale) are held in a RuntimeConfig dataclass
and passed explicitly through the pipeline rather than imported globally.

Usage:
    from config import SEASONS, HARMONICS_INPUTS, EXPORT
    from run_pipeline import build_runtime_config

    cfg = build_runtime_config()   # prompts user interactively
"""

from dataclasses import dataclass
import ee


# ---------------------------------------------------------------------------
# RuntimeConfig: populated interactively at pipeline startup
# ---------------------------------------------------------------------------

@dataclass
class RuntimeConfig:
    """
    Holds user-supplied runtime parameters.
    Created by run_pipeline.prompt_user() and passed through all stages.

    Attributes
    ----------
    aoi : ee.Geometry
        Area of interest: any GEE-compatible geometry.
    aoi_name : str
        Human-readable name for the AOI (used in export file names).
    scale_m : int
        Grid resolution in metres (10-1000).
    gee_project : str
        GEE project ID for ee.Initialize().
    start_date : str
        Analysis start date 'YYYY-MM-DD'.
    end_date : str
        Analysis end date 'YYYY-MM-DD'.
    use_cereal_mask : bool
        If True, masks to ESA World Cereal 10m cropland pixels.
    export_asset : bool
    export_drive : bool
    export_csv : bool
    dry_run : bool
    """
    aoi             : object   # ee.Geometry
    aoi_name        : str
    scale_m         : int
    gee_project     : str
    start_date      : str
    end_date        : str
    use_cereal_mask : bool = True
    export_asset    : bool = True
    export_drive    : bool = True
    export_csv      : bool = False
    dry_run         : bool = False
    spec            : str  = "v2"
    crs             : str  = None    # None -> legacy EPSG constant


# ---------------------------------------------------------------------------
# Time window: default 2020-2023 growing seasons
# ---------------------------------------------------------------------------
# Mediterranean water year: Oct to Jun (winter cereals, irrigated vegetables)
# Users can override start_date / end_date via the runtime prompt.

# Ingestion range. Pipeline v2 needs data from mid-2019, because the
# adjustment-set harmonics of season Y are fitted on the 12 months that end
# before the pre-season summer (1 Jul Y-1 to 30 Jun Y) and the rotation
# proxy compares each season with the one before it.
START_DATE = "2019-07-01"
END_DATE   = "2023-12-31"

# Range of the original (v1) full-period harmonics. Kept so that the
# submitted specification can be reproduced exactly: pipeline v1 fitted
# one harmonic model per cell over this range, with t = 0 at its start.
LEGACY_HARMONIC_START = "2020-01-01"
LEGACY_HARMONIC_END   = "2023-12-31"

# Export layout. "v2" (default) exports building blocks and builds the
# proxies in Python; "legacy" reproduces the 61-band v1 stack.
PIPELINE_SPEC_DEFAULT = "v2"

SEASONS = {
    2020: {"start": "2020-10-01", "end": "2021-06-30"},
    2021: {"start": "2021-10-01", "end": "2022-06-30"},
    2022: {"start": "2022-10-01", "end": "2023-06-30"},
}

YEARS = list(SEASONS.keys())

# Crop calendar windows used by pipeline v2 (see bands.py for the design)
from bands import CALENDAR  # noqa: E402


def window_dates(season_year, name):
    """
    Return (start, end) as 'YYYY-MM-DD' strings for calendar window `name`
    of the season that starts in autumn of `season_year`. End is exclusive.
    """
    (y0, m0, d0), (y1, m1, d1) = CALENDAR[name]
    return (f"{season_year + y0:04d}-{m0:02d}-{d0:02d}",
            f"{season_year + y1:04d}-{m1:02d}-{d1:02d}")


def utm_epsg(lon, lat):
    """EPSG code of the UTM zone containing (lon, lat), e.g. 'EPSG:32636'."""
    zone = int((lon + 180.0) // 6.0) + 1
    zone = min(max(zone, 1), 60)
    return f"EPSG:{32600 + zone if lat >= 0 else 32700 + zone}"


# ---------------------------------------------------------------------------
# Projection: UTM Zone 36N (covers Cyprus and eastern Mediterranean)
# ---------------------------------------------------------------------------
# For AOIs outside Cyprus, the user should update EPSG in the prompt.
EPSG = "EPSG:32636"   # legacy default; v2 derives the UTM zone from the AOI (utm_epsg)
CRS  = "EPSG:4326"   # WGS84 geographic: GEE native operations


# ---------------------------------------------------------------------------
# Band / index definitions
# ---------------------------------------------------------------------------

S2_BANDS_RAW   = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
S2_BANDS_NAMED = ["blue", "green", "red", "re1", "re2", "re3",
                  "nir", "nir2", "swir1", "swir2"]

S1_BANDS = ["VV", "VH"]

VI_NAMES = ["NDVI", "EVI", "NDWI", "LSWI"]

# All bands entering the harmonics model
# 7 bands × 6 coefficients = 42 harmonic features
# (VV_VH_ratio replaces raw VV/VH for the ratio channel)
HARMONICS_INPUTS = VI_NAMES + ["VV", "VH", "VV_VH_ratio"]


# ---------------------------------------------------------------------------
# Harmonics model parameters
# ---------------------------------------------------------------------------

HARMONIC_TERMS = ["constant", "t",
                  "cos_1", "sin_1",   # annual cycle
                  "cos_2", "sin_2"]   # semi-annual cycle

OMEGA = 1.0   # cycles per year


# ---------------------------------------------------------------------------
# Grid aggregation statistics
# ---------------------------------------------------------------------------
# Applied per grid cell when aggregating 10m pixels to the chosen resolution.
# All reducers run in GEE server-side: no local memory impact.

GRID_REDUCERS = ["mean", "median", "stdDev", "min", "max"]


# ---------------------------------------------------------------------------
# Cloud / quality masking thresholds
# ---------------------------------------------------------------------------

S2_CLOUD_PROB_THRESH = 35   # % cloud probability threshold
S2_NODATA_THRESH     = 0.1  # max fraction of masked pixels per image (v1/legacy)
# Pipeline v2: clouds are removed pixel by pixel (cloud probability and SCL),
# so the whole-image filter only needs to drop near-empty scenes. With 0.1
# whole winter months (Dec 2020, Jan 2022, Mar 2022, Mar 2023) had no image
# left over Paphos. Override with AGRI_S2_NODATA_THRESH.
import os as _os
S2_NODATA_THRESH_V2  = float(_os.environ.get("AGRI_S2_NODATA_THRESH", "0.6"))


# ---------------------------------------------------------------------------
# Export parameters
# ---------------------------------------------------------------------------
# drive_folder and asset_folder use aoi_name at runtime (see export.py)

EXPORT = {
    "drive_folder" : "agri_causal_{aoi_name}",   # formatted at runtime
    "asset_folder" : "projects/{gee_project}/assets/agri_{aoi_name}",
    "max_pixels"   : 1e10,
    "file_format"  : "GeoTIFF",
}


# ---------------------------------------------------------------------------
# ESA World Cereal mask
# ---------------------------------------------------------------------------
# ESA World Cereals 10m v100: binary cropland mask
# Applied to S2 collection when use_cereal_mask=True
# Restricts analysis to cereal crop pixels, excluding urban, forest, sea

ESA_CEREAL_ASSET   = "ESA/WorldCereal/2021/MODELS/v100"
ESA_CEREAL_PRODUCT = "wintercereals"   # or "temporarycrops"

# Land-cover products used by pipeline v2 (exported as per-cell fractions;
# the analysis sample is restricted in Python, see dml/sample.py)
ESA_WORLDCOVER_ASSET = "ESA/WorldCover/v100"           # 2020, 10 m
JRC_GSW_ASSET        = "JRC/GSW1_4/GlobalSurfaceWater"
ERA5_LAND_DAILY      = "ECMWF/ERA5_LAND/DAILY_AGGR"
CHIRPS_DAILY         = "UCSB-CHG/CHIRPS/DAILY"


# ---------------------------------------------------------------------------
# Known AOI presets (shown as examples in the runtime prompt)
# ---------------------------------------------------------------------------
# These are illustrative: the pipeline accepts any GEE-compatible geometry.
# They demonstrate the ENFIELD transferability objective: the same pipeline
# runs over Cyprus study sites, other Mediterranean regions, or any EU
# Member State with Copernicus coverage.

AOI_PRESETS = {
    "cyprus_full": {
        "description" : "Full Cyprus national boundary (FAO GAUL)",
        "geometry"    : lambda: (
            ee.FeatureCollection("FAO/GAUL/2015/level0")
            .filter(ee.Filter.eq("ADM0_NAME", "Cyprus"))
            .geometry()
        ),
    },
    "paphos": {
        "description" : "Paphos district: Acheleia, Timi, Mandria (cereal/citrus)",
        "geometry"    : lambda: ee.Geometry.Rectangle([32.35, 34.68, 32.65, 34.85]),
    },
    "nicosia_peristerona": {
        "description" : "Nicosia district: Peristerona valley (mixed cereals)",
        "geometry"    : lambda: ee.Geometry.Rectangle([33.05, 35.05, 33.25, 35.20]),
    },
    "larnaca_plains": {
        "description" : "Larnaca district: Dromolaxia, Kofinou (irrigated potatoes/vegetables)",
        "geometry"    : lambda: ee.Geometry.Rectangle([33.50, 34.82, 33.85, 35.00]),
    },
    "famagusta_kokkinohoria": {
        "description" : "Kokkinohoria (red villages) east of Famagusta: potato/watermelon/cereal rotation",
        "geometry"    : lambda: ee.Geometry.Rectangle([33.90, 34.95, 34.15, 35.10]),
    },
    "limassol_troodos": {
        "description" : "Troodos foothills / Limassol wine zone: low irrigation, high rotation variability",
        "geometry"    : lambda: ee.Geometry.Rectangle([32.85, 34.70, 33.20, 34.95]),
    },
    # ------------------------------------------------------------------ #
    # Mediterranean transferability set (EU + neighbours)                  #
    # Rainfed / mixed winter-cereal regions for cross-country validation.  #
    # Country is inferred from the AOI centroid for the map inset, or pass  #
    # --country explicitly to run_dml.py.                                   #
    # ------------------------------------------------------------------ #
    "puglia_tavoliere": {
        "description" : "Tavoliere delle Puglie, Italy - largest Italian durum-wheat plain",
        "geometry"    : lambda: ee.Geometry.Rectangle([15.30, 41.10, 16.05, 41.70]),
    },
    "sicily_catania": {
        "description" : "Catania plain, Sicily, Italy - cereals and citrus",
        "geometry"    : lambda: ee.Geometry.Rectangle([14.70, 37.20, 15.25, 37.65]),
    },
    "andalusia_seville": {
        "description" : "Guadalquivir valley, Seville, Spain - rainfed winter cereals",
        "geometry"    : lambda: ee.Geometry.Rectangle([-5.90, 37.15, -5.10, 37.75]),
    },
    "alentejo_portugal": {
        "description" : "Alentejo, Portugal - dryland wheat and montado",
        "geometry"    : lambda: ee.Geometry.Rectangle([-8.30, 38.30, -7.50, 38.90]),
    },
    "thessaly_greece": {
        "description" : "Thessaly plain, Greece - durum wheat and cotton",
        "geometry"    : lambda: ee.Geometry.Rectangle([22.10, 39.35, 22.85, 39.75]),
    },
    "beauce_france": {
        "description" : "Beauce, France - intensive rainfed wheat (temperate control)",
        "geometry"    : lambda: ee.Geometry.Rectangle([1.40, 47.95, 2.10, 48.45]),
    },
    "kairouan_tunisia": {
        "description" : "Kairouan plain, Tunisia - semi-arid cereals (non-EU Mediterranean)",
        "geometry"    : lambda: ee.Geometry.Rectangle([9.90, 35.45, 10.55, 35.95]),
    },
    "konya_turkey": {
        "description" : "Konya basin, Turkey - continental steppe wheat (non-EU control)",
        "geometry"    : lambda: ee.Geometry.Rectangle([32.30, 37.75, 33.10, 38.35]),
    },
    "custom_bbox": {
        "description" : "Custom bounding box: enter coordinates manually",
        "geometry"    : None,   # filled interactively
    },
    "custom_gaul": {
        "description" : "Any country or region by name via FAO GAUL",
        "geometry"    : None,   # filled interactively
    },
}


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Static constants loaded successfully.")
    print(f"Default seasons : {list(SEASONS.keys())}")
    print(f"Harmonic inputs : {HARMONICS_INPUTS}")
    print(f"Grid reducers   : {GRID_REDUCERS}")
    print(f"AOI presets     : {list(AOI_PRESETS.keys())}")
