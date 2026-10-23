"""
ingest/sentinel1.py
-------------------
Sentinel-1 GRD SAR ingestion for the Cyprus Agricultural Causal ML Pipeline.

Produces a preprocessed ImageCollection of VV and VH backscatter (dB)
with the following steps applied per image:
    1. Instrument mode / polarisation filter (IW, VV+VH)
    2. Orbit direction filter (DESCENDING preferred for consistency)
    3. Speckle filtering (boxcar mean — simple, GEE-native)
    4. Angle-based border noise removal
    5. VV/VH ratio band (cross-polarisation ratio, sensitive to crop structure)

All three bands (VV, VH, VV_VH_ratio) feed into the harmonics model.

Usage:
    import ee
    from ingest.sentinel1 import build_s1_collection

    ee.Initialize(project="enfield-eos")
    s1 = build_s1_collection()
    print(s1.size().getInfo())
"""

import ee
from config import START_DATE, END_DATE


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# GRD images with incidence angles outside this range have unreliable
# backscatter near the image edges — mask them out
ANGLE_MIN = 30.0   # degrees
ANGLE_MAX = 45.0   # degrees

# Boxcar kernel size for speckle filtering (pixels)
# 3×3 is conservative; increase to 5 if speckle is severe
SPECKLE_KERNEL_SIZE = 3


# ---------------------------------------------------------------------------
# Preprocessing steps
# ---------------------------------------------------------------------------

def _remove_border_noise(img):
    """
    Mask pixels near image edges using the local incidence angle band.
    Edge pixels have anomalously low or high angles due to terrain layover
    and are unreliable for agricultural backscatter analysis.
    """
    angle = img.select("angle")
    mask  = angle.gte(ANGLE_MIN).And(angle.lte(ANGLE_MAX))
    return img.updateMask(mask)


def _apply_speckle_filter(img):
    """
    Apply a boxcar (mean) speckle filter to VV and VH bands.
    Operates in linear power space, then converts back to dB.

    Note: GEE stores S1 GRD values in dB already. We convert to linear
    for the mean filter (averaging in log space is statistically incorrect),
    then convert back to dB after filtering.
    """
    kernel = ee.Kernel.square(radius=SPECKLE_KERNEL_SIZE, units="pixels")

    def _filter_band(band_name):
        linear = ee.Image(10).pow(img.select(band_name).divide(10))
        smoothed = linear.reduceNeighborhood(
            reducer=ee.Reducer.mean(),
            kernel=kernel
        )
        return smoothed.log10().multiply(10).rename(band_name)

    vv_filtered = _filter_band("VV")
    vh_filtered = _filter_band("VH")

    return (img
            .addBands(vv_filtered, overwrite=True)
            .addBands(vh_filtered, overwrite=True))


def _add_vv_vh_ratio(img):
    """
    Add VV/VH cross-polarisation ratio band (in dB: VV - VH).
    Sensitive to crop canopy structure and biomass — complements
    the individual backscatter channels in the harmonics model.
    """
    ratio = img.select("VV").subtract(img.select("VH")).rename("VV_VH_ratio")
    return img.addBands(ratio)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def build_s1_collection(
    aoi=None,
    start=None,
    end=None,
    orbit_direction="DESCENDING",
    apply_speckle_filter=True,
):
    """
    Build a preprocessed Sentinel-1 GRD ImageCollection.

    Parameters
    ----------
    aoi : ee.Geometry, optional
        Area of interest. Defaults to config.AOI (Cyprus).
    start : str, optional
        Start date 'YYYY-MM-DD'. Defaults to config.START_DATE.
    end : str, optional
        End date 'YYYY-MM-DD'. Defaults to config.END_DATE.
    orbit_direction : str
        'DESCENDING' (default) or 'ASCENDING'. Use one direction only
        to avoid mixing viewing geometries in the harmonics model.
    apply_speckle_filter : bool
        If True, applies boxcar mean speckle filter. Default True.

    Returns
    -------
    ee.ImageCollection
        Images with bands: VV (dB), VH (dB), VV_VH_ratio (dB), angle.
    """
    if aoi is None: raise ValueError("aoi must be provided — pass cfg.aoi")
    start = start or START_DATE
    end   = end   or END_DATE

    collection = (ee.ImageCollection("COPERNICUS/S1_GRD")
                    .filterBounds(aoi)
                    .filterDate(start, end)
                    .filter(ee.Filter.eq("instrumentMode", "IW"))
                    .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
                    .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
                    .filter(ee.Filter.eq("orbitProperties_pass", orbit_direction))
                    .select(["VV", "VH", "angle"]))

    collection = collection.map(_remove_border_noise)

    if apply_speckle_filter:
        collection = collection.map(_apply_speckle_filter)

    collection = collection.map(_add_vv_vh_ratio)

    return collection


# ---------------------------------------------------------------------------
# Seasonal composite helper
# ---------------------------------------------------------------------------

def seasonal_median(s1_collection, season_dict):
    """
    Compute per-season median composites from a pre-built S1 collection.

    Parameters
    ----------
    s1_collection : ee.ImageCollection
        Output of build_s1_collection().
    season_dict : dict
        e.g. {2020: {"start": "2020-10-01", "end": "2021-06-30"}, ...}

    Returns
    -------
    dict
        {year: ee.Image} median composite per growing season.
    """
    composites = {}
    for year, window in season_dict.items():
        median = (s1_collection
                  .filterDate(window["start"], window["end"])
                  .median()
                  .set("year", year)
                  .set("season_start", window["start"])
                  .set("season_end", window["end"]))
        composites[year] = median
    return composites


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ee.Initialize(project="enfield-eos")

    s1 = build_s1_collection()

    count = s1.size().getInfo()
    print(f"Images in collection : {count}")

    sample = s1.first()
    bands  = sample.bandNames().getInfo()
    print(f"Bands in first image : {bands}")

    dates = (s1.aggregate_array("system:time_start")
               .map(lambda t: ee.Date(t).format("YYYY-MM-dd"))
               .getInfo())
    print(f"First date : {dates[0]}")
    print(f"Last date  : {dates[-1]}")
