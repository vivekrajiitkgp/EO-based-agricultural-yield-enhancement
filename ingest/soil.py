"""
ingest/soil.py
--------------
SoilGrids static soil property ingestion for the Cyprus Agricultural
Causal ML Pipeline.

Loads six soil properties from the ISRIC SoilGrids 250m v2.0 dataset
available as GEE assets. All layers are static (no time dimension) and
serve exclusively as confounders in the DML adjustment set — they capture
baseline soil conditions that influence both treatment assignment (e.g.
irrigation is more common on sandy soils) and yield outcomes independently
of any agricultural practice.

Properties loaded (surface horizon, 0–30 cm depth average):
    bdod   — bulk density (cg/cm³)
    cec    — cation exchange capacity (mmol/kg)
    clay   — clay content (g/kg)
    sand   — sand content (g/kg)
    soc    — soil organic carbon (dg/kg)
    phh2o  — soil pH in water (pH × 10)

Each property is loaded as a single-band image, rescaled to standard
units, and stacked into one multi-band soil covariate image.

Usage:
    import ee
    from ingest.soil import build_soil_stack

    ee.Initialize(project="enfield-eos")
    soil = build_soil_stack()
    print(soil.bandNames().getInfo())
"""

import ee
from config import EPSG


# ---------------------------------------------------------------------------
# SoilGrids GEE asset paths and rescaling factors
# ---------------------------------------------------------------------------
# SoilGrids v2.0 values are stored as integers with a conversion factor.
# Dividing by the factor gives standard SI units.
# Depth slices available: 0-5, 5-15, 15-30, 30-60, 60-100, 100-200 cm.
# We average 0-5, 5-15, and 15-30 cm slices to represent the 0-30 cm
# root zone relevant for annual crops in Cyprus.

SOILGRIDS_LAYERS = {
    "bdod": {
        "asset"  : "projects/soilgrids-isric/bdod_mean",
        "bands"  : ["bdod_0-5cm_mean", "bdod_5-15cm_mean", "bdod_15-30cm_mean"],
        "factor" : 100.0,   # cg/cm³ → g/cm³
        "units"  : "g/cm3",
    },
    "cec": {
        "asset"  : "projects/soilgrids-isric/cec_mean",
        "bands"  : ["cec_0-5cm_mean", "cec_5-15cm_mean", "cec_15-30cm_mean"],
        "factor" : 10.0,    # mmol(c)/kg → cmol(c)/kg
        "units"  : "cmol/kg",
    },
    "clay": {
        "asset"  : "projects/soilgrids-isric/clay_mean",
        "bands"  : ["clay_0-5cm_mean", "clay_5-15cm_mean", "clay_15-30cm_mean"],
        "factor" : 10.0,    # g/kg → %
        "units"  : "percent",
    },
    "sand": {
        "asset"  : "projects/soilgrids-isric/sand_mean",
        "bands"  : ["sand_0-5cm_mean", "sand_5-15cm_mean", "sand_15-30cm_mean"],
        "factor" : 10.0,    # g/kg → %
        "units"  : "percent",
    },
    "soc": {
        "asset"  : "projects/soilgrids-isric/soc_mean",
        "bands"  : ["soc_0-5cm_mean", "soc_5-15cm_mean", "soc_15-30cm_mean"],
        "factor" : 10.0,    # dg/kg → g/kg
        "units"  : "g/kg",
    },
    "phh2o": {
        "asset"  : "projects/soilgrids-isric/phh2o_mean",
        "bands"  : ["phh2o_0-5cm_mean", "phh2o_5-15cm_mean", "phh2o_15-30cm_mean"],
        "factor" : 10.0,    # pH × 10 → pH
        "units"  : "pH",
    },
}


# ---------------------------------------------------------------------------
# Per-property loader
# ---------------------------------------------------------------------------

def _load_property(name, spec, aoi):
    """
    Load one SoilGrids property, average the 0–30 cm depth slices,
    rescale to standard units, and clip to AOI.

    Returns a single-band ee.Image named after the property.
    """
    img = ee.Image(spec["asset"]).select(spec["bands"])

    # Mean across the three depth slices (equal weighting)
    mean_depth = img.reduce(ee.Reducer.mean())

    # Rescale to standard units
    rescaled = mean_depth.divide(spec["factor"]).rename(name)

    return rescaled.clip(aoi)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def build_soil_stack(aoi=None):
    """
    Build a single multi-band static soil covariate image.

    Parameters
    ----------
    aoi : ee.Geometry, optional
        Area of interest. Defaults to config.AOI (Cyprus).

    Returns
    -------
    ee.Image
        Six-band image with bands: bdod, cec, clay, sand, soc, phh2o.
        Native SoilGrids resolution ~250 m; reproject to SCALE_M
        using .reproject() downstream in stack.py if needed.
    """
    if aoi is None: raise ValueError("aoi must be provided — pass cfg.aoi")

    layers = [
        _load_property(name, spec, aoi)
        for name, spec in SOILGRIDS_LAYERS.items()
    ]

    # Stack all six bands into one image
    soil_stack = ee.Image.cat(layers)

    return soil_stack


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ee.Initialize(project="enfield-eos")

    soil = build_soil_stack()

    bands = soil.bandNames().getInfo()
    print(f"Soil bands : {bands}")

    # Sample mean values over Cyprus for a quick plausibility check
    stats = soil.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=AOI,
        scale=1000,       # coarse for speed
        maxPixels=1e8,
    ).getInfo()

    print("Mean values over Cyprus:")
    for band, val in stats.items():
        units = SOILGRIDS_LAYERS[band]["units"] if band in SOILGRIDS_LAYERS else ""
        print(f"  {band:8s} : {val:.3f}  {units}")
