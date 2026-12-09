"""
ingest/landcover.py
-------------------
Per-cell land-cover composition for pipeline v2.

A 100 m cell mixes parcels, margins and other covers. Pipeline v1 could not
adjust for this within-cell composition and applied the WorldCereal mask
only optionally. Pipeline v2 exports the composition as fractions (0-1) of
each analysis cell, computed from 10 m products with reduceResolution:

    lc_*            ESA WorldCover 2020 (v100) class fractions:
                    tree, shrub, grass, crop, built, bare, water, wetland
    wc_tempcrops    ESA WorldCereal 2021 temporary crops
    wc_wintercereals ESA WorldCereal 2021 winter cereals
    wc_irrigation   ESA WorldCereal 2021 active irrigation (any season);
                    used only to validate the irrigation proxy, not in X
    jrc_water       JRC Global Surface Water, occurrence >= 50 %

The fractions are covariates (composition and crop-type context) and define
the analysis sample in Python (dml/sample.py), so the restriction is
explicit, documented in sample_flow.csv, and can be varied without a new
export. Nothing is masked at export.

Pixels outside the WorldCover tiles (open sea far from land) are counted as
water, so the sea never enters the sample as low-greenness land.
"""

import ee

from config import (ESA_WORLDCOVER_ASSET, ESA_CEREAL_ASSET, JRC_GSW_ASSET)

WORLDCOVER_CLASSES = {
    "lc_tree": [10], "lc_shrub": [20], "lc_grass": [30], "lc_crop": [40],
    "lc_built": [50], "lc_bare": [60], "lc_water": [80], "lc_wetland": [90, 95],
}


def _fraction(binary_img, name, crs, scale):
    max_px = int(min(65535, (scale / 10.0) ** 2 * 1.5 + 16))
    return (binary_img.toFloat()
              .reduceResolution(reducer=ee.Reducer.mean(), maxPixels=max_px)
              .reproject(crs=crs, scale=scale)
              .rename(name))


def _worldcereal(product):
    col = (ee.ImageCollection(ESA_CEREAL_ASSET)
             .filter(ee.Filter.eq("product", product))
             .select("classification"))
    # Classification is 100 for the product class and masked/0 otherwise;
    # max over seasons/zones gives "present in any season".
    # A composite has no native projection (it defaults to 1 degree), and
    # reduceResolution would then average over the wrong footprint, so the
    # 10 m projection of the source tiles is restored first.
    native = ee.Projection("EPSG:4326").atScale(10)
    return ee.Image(ee.Algorithms.If(
        col.size().gt(0),
        col.max().setDefaultProjection(native).eq(100).unmask(0),
        ee.Image.constant(0)))


def build_landcover_fractions(aoi, crs, scale):
    """Return the 12-band composition image (bands.LANDCOVER_BANDS)."""
    wcov = ee.ImageCollection(ESA_WORLDCOVER_ASSET).first().select("Map")
    # outside WorldCover tiles -> water (80)
    wcov = wcov.unmask(80).clip(aoi)

    bands = []
    for name, codes in WORLDCOVER_CLASSES.items():
        hit = wcov.eq(codes[0])
        for c in codes[1:]:
            hit = hit.Or(wcov.eq(c))
        bands.append(_fraction(hit, name, crs, scale))

    bands.append(_fraction(_worldcereal("temporarycrops"), "wc_tempcrops", crs, scale))
    bands.append(_fraction(_worldcereal("wintercereals"), "wc_wintercereals", crs, scale))
    bands.append(_fraction(_worldcereal("irrigation"), "wc_irrigation", crs, scale))

    occ = ee.Image(JRC_GSW_ASSET).select("occurrence").unmask(0)
    bands.append(_fraction(occ.gte(50), "jrc_water", crs, scale))

    return ee.Image.cat(bands).clip(aoi).toFloat()
