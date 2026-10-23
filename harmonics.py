"""
harmonics.py
------------
Harmonic feature engineering for the Cyprus Agricultural Causal ML Pipeline.

Fits a three-year harmonic regression model per pixel per input band:

    Y(t) = c0                           intercept
         + c1 * t                       linear trend
         + c2 * cos(2π * t)             annual cosine
         + c3 * sin(2π * t)             annual sine
         + c4 * cos(4π * t)             semi-annual cosine
         + c5 * sin(4π * t)             semi-annual sine

where t is fractional year (e.g. 2021.5 = mid-2021).

Applied to all bands in HARMONICS_INPUTS (NDVI, EVI, NDWI, LSWI,
VV, VH, VV_VH_ratio) plus rainfall (precip_chirps), producing
6 coefficients × 8 bands = 48 phenology features per pixel.

These coefficients are the primary confounder representation fed into
the DML nuisance models. They encode:
    c0  — baseline signal level
    c1  — multi-year trend (greening, degradation, irrigation expansion)
    c2/c3 — annual phenology amplitude and phase
    c4/c5 — sub-seasonal (bimodal crop) amplitude and phase

The module is intentionally band-agnostic: pass any ImageCollection
with a consistent set of bands and it returns the coefficient image.

Usage:
    import ee
    from harmonics import fit_harmonics

    ee.Initialize(project="enfield-eos")

    # Build input collections (from ingest modules)
    from ingest.sentinel2 import build_s2_collection
    s2 = build_s2_collection()

    # Fit harmonics on NDVI only (for testing)
    coef_img = fit_harmonics(s2, bands=["NDVI"])
    print(coef_img.bandNames().getInfo())
"""

import ee
import math
from config import START_DATE, END_DATE, HARMONICS_INPUTS, OMEGA


# ---------------------------------------------------------------------------
# Time variable
# ---------------------------------------------------------------------------

def _add_time_band(img):
    """
    Add a fractional-year time band 't' to each image.
    t = 0 at START_DATE, increases by 1 per year.
    This keeps coefficient magnitudes interpretable and numerically stable.
    """
    t = (img.date()
           .difference(ee.Date(START_DATE), "year")
           .float())
    return img.addBands(ee.Image.constant(t).rename("t").float())


# ---------------------------------------------------------------------------
# Harmonic predictor bands
# ---------------------------------------------------------------------------

def _add_harmonic_bands(img):
    """
    Add six harmonic predictor bands to each image:
        constant, t, cos_1, sin_1, cos_2, sin_2

    cos_1 / sin_1 : annual cycle    (2π * OMEGA * t)
    cos_2 / sin_2 : semi-annual     (4π * OMEGA * t)
    """
    t = img.select("t")

    cos_1 = t.multiply(2 * math.pi * OMEGA).cos().rename("cos_1")
    sin_1 = t.multiply(2 * math.pi * OMEGA).sin().rename("sin_1")
    cos_2 = t.multiply(4 * math.pi * OMEGA).cos().rename("cos_2")
    sin_2 = t.multiply(4 * math.pi * OMEGA).sin().rename("sin_2")

    return (img
            .addBands(ee.Image.constant(1).rename("constant").float())
            .addBands(t)
            .addBands(cos_1)
            .addBands(sin_1)
            .addBands(cos_2)
            .addBands(sin_2))


# ---------------------------------------------------------------------------
# Harmonic regression (per band)
# ---------------------------------------------------------------------------

PREDICTOR_BANDS = ["constant", "t", "cos_1", "sin_1", "cos_2", "sin_2"]
N_PREDICTORS    = len(PREDICTOR_BANDS)   # 6


def _fit_one_band(collection, band):
    """
    Fit the harmonic model for a single response band.
    Returns a zero-coefficient image if the collection is empty,
    which prevents GEE linearRegression crashes over AOIs with
    sparse satellite coverage (e.g. cloud-affected mountain areas).
    """
    out_names = [
        f"{band}_c0", f"{band}_c1",
        f"{band}_cos1", f"{band}_sin1",
        f"{band}_cos2", f"{band}_sin2",
    ]
    zero_img = ee.Image.constant([0, 0, 0, 0, 0, 0]).rename(out_names).toFloat()

    def _do_fit(col):
        stacked = col.select(PREDICTOR_BANDS + [band])
        result = stacked.reduce(
            ee.Reducer.linearRegression(numX=N_PREDICTORS, numY=1)
        )
        coef = (result
                .select("coefficients")
                .arrayFlatten([PREDICTOR_BANDS, [band]]))
        return coef.rename(out_names)

    return ee.Image(ee.Algorithms.If(
        collection.size().gt(N_PREDICTORS),
        _do_fit(collection),
        zero_img
    ))


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def fit_harmonics(collection, bands=None, aoi=None):
    """
    Fit harmonic regression for all specified bands and return a
    single stacked coefficient image.

    Parameters
    ----------
    collection : ee.ImageCollection
        Input time series. Must contain all bands listed in `bands`.
        Typically the merged output of S2 + S1 + rainfall ingest modules.
    bands : list of str, optional
        Bands to fit. Defaults to config.HARMONICS_INPUTS.
    aoi : ee.Geometry, optional
        Used only for clipping the output. Defaults to config.AOI.

    Returns
    -------
    ee.Image
        Multi-band image of harmonic coefficients.
        Total bands = len(bands) × 6.
        Band naming: {band}_{coef} e.g. 'NDVI_c0', 'NDVI_cos1', ...
    """
    bands = bands or HARMONICS_INPUTS
    if aoi is None: raise ValueError("aoi must be provided — pass cfg.aoi")

    # Add time and predictor bands to every image in the collection
    prepared = (collection
                .map(_add_time_band)
                .map(_add_harmonic_bands))

    # Fit per band and collect coefficient images
    coef_bands = [_fit_one_band(prepared, b) for b in bands]

    # Stack all coefficient images into one multi-band image
    coef_stack = ee.Image.cat(coef_bands).clip(aoi)

    return coef_stack


# ---------------------------------------------------------------------------
# Amplitude and phase helpers (optional — for interpretation)
# ---------------------------------------------------------------------------

def add_amplitude_phase(coef_img, band, cycle="annual"):
    """
    Derive amplitude and phase from sine/cosine pairs for a given band.
    Useful for visual QA — amplitude maps show phenological intensity,
    phase maps show the timing of the peak.

    Parameters
    ----------
    coef_img : ee.Image
        Output of fit_harmonics().
    band : str
        Input band name (e.g. 'NDVI').
    cycle : str
        'annual' (cos1/sin1) or 'semiannual' (cos2/sin2).

    Returns
    -------
    ee.Image
        Two-band image: {band}_{cycle}_amplitude, {band}_{cycle}_phase
    """
    suffix = "1" if cycle == "annual" else "2"
    cos_b  = coef_img.select(f"{band}_cos{suffix}")
    sin_b  = coef_img.select(f"{band}_sin{suffix}")

    amplitude = (cos_b.pow(2)
                     .add(sin_b.pow(2))
                     .sqrt()
                     .rename(f"{band}_{cycle}_amplitude"))

    phase = (sin_b.atan2(cos_b)
                  .rename(f"{band}_{cycle}_phase"))

    return amplitude.addBands(phase)


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ee.Initialize(project="enfield-eos")

    from ingest.sentinel2 import build_s2_collection

    print("Building S2 collection...")
    s2 = build_s2_collection()

    print("Fitting harmonics on NDVI (test run)...")
    coef = fit_harmonics(s2, bands=["NDVI"])

    band_names = coef.bandNames().getInfo()
    print(f"Coefficient bands : {band_names}")

    # Sample coefficients at a single point (Nicosia plain — arable land)
    test_point = ee.Geometry.Point([33.36, 35.16])
    sample = coef.sample(
        region=test_point,
        scale=100,
        numPixels=1
    ).first().toDictionary().getInfo()

    print("Coefficients at test point (Nicosia plain):")
    for k, v in sample.items():
        print(f"  {k:20s} : {v:.4f}")
