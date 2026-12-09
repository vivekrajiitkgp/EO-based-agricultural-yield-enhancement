"""
ingest/sentinel2.py
-------------------
Sentinel-2 Surface Reflectance ingestion for the Cyprus Agricultural
Causal ML Pipeline.

Produces a cloud-masked, band-renamed ImageCollection with four
vegetation/water indices appended per image:
    NDVI: normalised difference vegetation index
    EVI: enhanced vegetation index (less NIR saturation)
    NDWI: normalised difference water index (Gao 1996, SWIR-based)
    LSWI: land surface water index (NIR / SWIR1 ratio variant)

All four feed directly into the harmonics model in harmonics.py.

Usage:
    import ee
    from ingest.sentinel2 import build_s2_collection

    ee.Initialize(project="enfield-eos")
    s2 = build_s2_collection()          # uses config defaults
    print(s2.size().getInfo())          # sanity check image count
"""

import ee
from config import (
    START_DATE, END_DATE,
    S2_BANDS_RAW, S2_BANDS_NAMED,
    S2_CLOUD_PROB_THRESH,
    S2_NODATA_THRESH,
)


# ---------------------------------------------------------------------------
# Cloud masking
# ---------------------------------------------------------------------------
# Strategy: join S2_SR_HARMONIZED with S2_CLOUD_PROBABILITY on system:index,
# then mask pixels where cloud probability exceeds threshold.
# This is more reliable than the QA60 bitmask for Mediterranean summer haze.

def _join_cloud_probability(s2_sr, s2_clouds):
    """
    Join S2 SR collection with S2 cloud probability collection.
    Returns an ImageCollection where each image carries a 'cloud_prob' band.
    """
    join = ee.Join.saveFirst("cloud_prob_img")
    condition = ee.Filter.equals(
        leftField="system:index",
        rightField="system:index"
    )
    joined = join.apply(s2_sr, s2_clouds, condition)

    def _add_cloud_band(img):
        img       = ee.Image(img)   # cast Feature → Image
        cloud_img = ee.Image(img.get("cloud_prob_img")).select("probability")
        return img.addBands(cloud_img.rename("cloud_prob"))

    return ee.ImageCollection(joined.map(_add_cloud_band))


def _mask_clouds(img):
    """
    Mask pixels with cloud probability > threshold.
    Also masks saturated / defective pixels using SCL band (Scene Classification).
    SCL values masked: 1 (saturated), 3 (cloud shadow), 8 (med cloud), 9 (high cloud), 10 (cirrus).
    """
    cloud_mask = img.select("cloud_prob").lt(S2_CLOUD_PROB_THRESH)

    scl = img.select("SCL")
    scl_mask = (scl.neq(1)   # saturated / defective
                  .And(scl.neq(3))   # cloud shadow
                  .And(scl.neq(8))   # medium probability cloud
                  .And(scl.neq(9))   # high probability cloud
                  .And(scl.neq(10))) # thin cirrus

    return img.updateMask(cloud_mask.And(scl_mask))


# ---------------------------------------------------------------------------
# Band renaming
# ---------------------------------------------------------------------------

def _rename_bands(img):
    """Rename raw S2 band codes to human-readable names defined in config."""
    return img.select(S2_BANDS_RAW).rename(S2_BANDS_NAMED)


# ---------------------------------------------------------------------------
# Vegetation and water index computation
# ---------------------------------------------------------------------------

def _add_ndvi(img):
    # NDVI = (NIR - Red) / (NIR + Red)
    ndvi = img.normalizedDifference(["nir", "red"]).rename("NDVI")
    return img.addBands(ndvi)


def _add_evi(img):
    # EVI = 2.5 * (NIR - Red) / (NIR + 6*Red - 7.5*Blue + 1)
    # Scaled reflectance: divide by 10000 first, result stays in [-1, 1]
    nir  = img.select("nir").divide(10000)
    red  = img.select("red").divide(10000)
    blue = img.select("blue").divide(10000)
    evi = (nir.subtract(red)
              .multiply(2.5)
              .divide(nir.add(red.multiply(6))
                         .subtract(blue.multiply(7.5))
                         .add(1))
              .rename("EVI"))
    return img.addBands(evi)


def _add_ndwi(img):
    # NDWI (Gao 1996) = (NIR - SWIR1) / (NIR + SWIR1)
    # Sensitive to canopy water content: complements NDVI under drought stress
    ndwi = img.normalizedDifference(["nir", "swir1"]).rename("NDWI")
    return img.addBands(ndwi)


def _add_lswi(img):
    # LSWI = (NIR - SWIR1) / (NIR + SWIR1)  [same formula as NDWI Gao]
    # Retained separately as LSWI for consistency with the proposal's band list.
    # In practice LSWI and NDWI(Gao) are identical here; swap swir2 if preferred.
    lswi = img.normalizedDifference(["nir2", "swir1"]).rename("LSWI")
    return img.addBands(lswi)


def _add_ndre(img):
    # NDRE = (B8A - B5) / (B8A + B5): narrow NIR against the first red-edge
    # band. Both bands are 20 m. Red-edge reflectance responds to canopy
    # chlorophyll with less saturation than red, which is why NDRE (and the
    # canopy chlorophyll content index built from it, see dml/proxies.py)
    # is used for the canopy nitrogen-status proxy of pipeline v2.
    ndre = img.normalizedDifference(["nir2", "re1"]).rename("NDRE")
    return img.addBands(ndre)


def _add_all_indices(img):
    """Chain all index additions onto one image."""
    img = _add_ndvi(img)
    img = _add_evi(img)
    img = _add_ndwi(img)
    img = _add_lswi(img)
    img = _add_ndre(img)
    return img


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def build_s2_collection(
    aoi=None,
    start=None,
    end=None,
    add_indices=True,
    filter_coverage=True,
    verify=True,
    nodata_thresh=None,
):
    """
    Build a cloud-masked Sentinel-2 SR ImageCollection with indices.

    Parameters
    ----------
    aoi : ee.Geometry, optional
        Area of interest. Defaults to config.AOI (Cyprus).
    start : str, optional
        Start date 'YYYY-MM-DD'. Defaults to config.START_DATE.
    end : str, optional
        End date 'YYYY-MM-DD'. Defaults to config.END_DATE.
    add_indices : bool
        If True, appends NDVI, EVI, NDWI, LSWI bands. Default True.
    filter_coverage : bool
        If True, drops images with excessive cloud/nodata over the part of
        the AOI they cover. Default True.
    verify : bool
        If True, counts the images once (one blocking call) and stops with
        an explicit error when the collection is empty. Default True.

    Returns
    -------
    ee.ImageCollection
        Images with bands: blue, green, red, re1 to re3, nir, nir2,
        swir1, swir2, cloud_prob, SCL [+ NDVI, EVI, NDWI, LSWI].
    """
    if aoi is None: raise ValueError("aoi must be provided: pass cfg.aoi")
    start = start or START_DATE
    end   = end   or END_DATE

    # Load SR and cloud probability collections
    s2_sr = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
               .filterBounds(aoi)
               .filterDate(start, end)
               .select(S2_BANDS_RAW + ["SCL"]))

    s2_cloud = (ee.ImageCollection("COPERNICUS/S2_CLOUD_PROBABILITY")
                  .filterBounds(aoi)
                  .filterDate(start, end))

    # Join → cloud mask → rename bands
    collection = (_join_cloud_probability(s2_sr, s2_cloud)
                  .map(_mask_clouds)
                  .map(_rename_bands))

    # Append vegetation/water indices
    if add_indices:
        collection = collection.map(_add_all_indices)

    # Drop near-empty images
    # GEE requires setting a property via .map() first, then filtering on it.
    thresh = S2_NODATA_THRESH if nodata_thresh is None else float(nodata_thresh)
    if filter_coverage:
        # Keep images that are mostly clear over the part of the AOI they
        # actually cover. Measuring the valid fraction over the whole AOI
        # silently assumes the AOI fits inside one Sentinel-2 granule: it
        # does for the Cyprus sub-areas, but for larger AOIs (e.g. the
        # Tavoliere, 63 x 66 km) no single image covers 90% of the AOI,
        # every image is dropped, and every S2-derived band collapses to its
        # fill value. Intersecting with the image footprint keeps the
        # intended meaning and is independent of AOI size.
        def _tag_valid_frac(img):
            footprint = img.geometry().intersection(aoi, ee.ErrorMargin(100))
            frac = (img.select("NDVI").mask()
                       .reduceRegion(
                           reducer   = ee.Reducer.mean(),
                           geometry  = footprint,
                           scale     = 500,
                           maxPixels = 1e8,
                           bestEffort= True,
                       ).getNumber("NDVI"))
            return img.set("valid_frac", frac)

        collection = (collection
                      .map(_tag_valid_frac)
                      .filter(ee.Filter.gte("valid_frac", 1.0 - thresh)))

    if verify:
        n = int(collection.size().getInfo())
        print(f"[s2] Collection built: {n} image(s) after cloud/coverage filtering.")
        if n == 0:
            raise RuntimeError(
                "Sentinel-2 collection is EMPTY after filtering. Every S2-derived "
                "band would be a fill value. Check the AOI, the date range and "
                f"nodata threshold={thresh}.")
        if n < 20:
            print(f"[s2] WARNING: only {n} image(s); harmonic fits and window "
                  "composites will be poorly constrained.")

    return collection


# ---------------------------------------------------------------------------
# Seasonal composite helper
# ---------------------------------------------------------------------------

def seasonal_median(s2_collection, season_dict):
    """
    Compute per-season median composites from a pre-built S2 collection.

    Parameters
    ----------
    s2_collection : ee.ImageCollection
        Output of build_s2_collection().
    season_dict : dict
        e.g. {2020: {"start": "2020-10-01", "end": "2021-06-30"}, ...}

    Returns
    -------
    dict
        {year: ee.Image} median composite per growing season.
    """
    composites = {}
    for year, window in season_dict.items():
        median = (s2_collection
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

    s2 = build_s2_collection(aoi=ee.Geometry.Rectangle([32.35, 34.68, 32.65, 34.85]))

    count = s2.size().getInfo()
    print(f"Images in collection : {count}")

    # Inspect one image's band names
    sample = s2.first()
    bands  = sample.bandNames().getInfo()
    print(f"Bands in first image : {bands}")

    # Quick date range check
    dates = (s2.aggregate_array("system:time_start")
               .map(lambda t: ee.Date(t).format("YYYY-MM-dd"))
               .getInfo())
    print(f"First date : {dates[0]}")
    print(f"Last date  : {dates[-1]}")
