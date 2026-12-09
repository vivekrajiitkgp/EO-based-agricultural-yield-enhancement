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
    c0: baseline signal level
    c1: multi-year trend (greening, degradation, irrigation expansion)
    c2/c3: annual phenology amplitude and phase
    c4/c5: sub-seasonal (bimodal crop) amplitude and phase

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
from config import (HARMONICS_INPUTS, OMEGA,
                    LEGACY_HARMONIC_START, LEGACY_HARMONIC_END)


# ---------------------------------------------------------------------------
# Time variable
# ---------------------------------------------------------------------------

def _time_band_adder(t0):
    """
    Return a mapper that adds a fractional-year time band 't' to each image,
    with t = 0 at `t0` and increasing by 1 per year. The origin matters for
    c0 (level at t0) and for the phase of the harmonic terms, so it is
    passed explicitly: the legacy full-period fit uses 2020-01-01 (as in
    pipeline v1) and the pre-season fits use the start of their window, so
    that the phase origin is 1 October in every season.
    """
    t0 = ee.Date(t0)

    def _add(img):
        t = img.date().difference(t0, "year").float()
        return img.addBands(ee.Image.constant(t).rename("t").float())
    return _add


def _add_time_band(img):
    """Backward-compatible mapper: t = 0 at the legacy origin (2020-01-01)."""
    return _time_band_adder(LEGACY_HARMONIC_START)(img)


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


def _fit_one_band(collection, band, prefix=""):
    """
    Fit the harmonic model for a single response band.
    Returns a zero-coefficient image if the collection is empty,
    which prevents GEE linearRegression crashes over AOIs with
    sparse satellite coverage (e.g. cloud-affected mountain areas).
    """
    out_names = [
        f"{prefix}{band}_c0", f"{prefix}{band}_c1",
        f"{prefix}{band}_cos1", f"{prefix}{band}_sin1",
        f"{prefix}{band}_cos2", f"{prefix}{band}_sin2",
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

def fit_harmonics(collection, bands=None, aoi=None, t0=None, prefix=""):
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
    t0 : str, optional
        Time origin 'YYYY-MM-DD' (t = 0). Defaults to the legacy origin
        2020-01-01, which reproduces pipeline v1.
    prefix : str
        Prefix for the output band names, e.g. 'pre_' or 'fp_'.

    Returns
    -------
    ee.Image
        Multi-band image of harmonic coefficients.
        Total bands = len(bands) × 6.
        Band naming: {band}_{coef} e.g. 'NDVI_c0', 'NDVI_cos1', ...
    """
    bands = bands or HARMONICS_INPUTS
    if aoi is None: raise ValueError("aoi must be provided: pass cfg.aoi")

    # Add time and predictor bands to every image in the collection
    prepared = (collection
                .map(_time_band_adder(t0 or LEGACY_HARMONIC_START))
                .map(_add_harmonic_bands))

    # Fit per band and collect coefficient images
    coef_bands = [_fit_one_band(prepared, b, prefix) for b in bands]

    # Stack all coefficient images into one multi-band image
    coef_stack = ee.Image.cat(coef_bands).clip(aoi)

    return coef_stack


def fit_harmonics_window(collection, bands, aoi, start, end, prefix):
    """
    Fit the harmonic model on observations in [start, end) only, with the
    time origin at `start`. Used for the season-specific, strictly
    pre-season adjustment set of pipeline v2 (prefix 'pre_') and for the
    legacy full-period fit (prefix 'fp_', start 2020-01-01).
    """
    return fit_harmonics(collection.filterDate(start, end), bands=bands,
                         aoi=aoi, t0=start, prefix=prefix)


def fit_legacy_harmonics(collection, bands, aoi, prefix=""):
    """Full-period fit exactly as in pipeline v1 (2020-01-01 to 2023-12-31)."""
    return fit_harmonics_window(collection, bands, aoi,
                                LEGACY_HARMONIC_START, LEGACY_HARMONIC_END,
                                prefix)


# ---------------------------------------------------------------------------
# Amplitude and phase helpers (optional: for interpretation)
# ---------------------------------------------------------------------------

def add_amplitude_phase(coef_img, band, cycle="annual"):
    """
    Derive amplitude and phase from sine/cosine pairs for a given band.
    Useful for visual QA: amplitude maps show phenological intensity,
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

    # Sample coefficients at a single point (Nicosia plain: arable land)
    test_point = ee.Geometry.Point([33.36, 35.16])
    sample = coef.sample(
        region=test_point,
        scale=100,
        numPixels=1
    ).first().toDictionary().getInfo()

    print("Coefficients at test point (Nicosia plain):")
    for k, v in sample.items():
        print(f"  {k:20s} : {v:.4f}")
