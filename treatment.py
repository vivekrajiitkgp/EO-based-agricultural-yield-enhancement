"""
treatment.py
------------
Treatment proxy detection for the Cyprus Agricultural Causal ML Pipeline.

Derives binary and continuous treatment proxies from EO time series.
These proxies approximate the agricultural practices whose causal effects
on yield we want to estimate via DML:

    IRRIGATION: persistent greenness / soil moisture during dry season
    SOWING_DATE: onset of greenup relative to seasonal median
    COVER_CROPPING: vegetation presence during summer fallow window
    FERTILISATION: rate and peak of green-up (indirect proxy)
    CROP_ROTATION: inter-annual dissimilarity of peak-season NDVI

Each function returns an ee.Image (one band per proxy, one value per pixel
per season) suitable for stacking into the DML treatment/covariate layer.

Proxy construction rationale and literature basis
--------------------------------------------------
Each proxy is constructed from EO time series rather than ground-truth
labels. The agronomic and methodological justification for each:

    IRRIGATION: dry-season NDVI persistence plus SAR soil moisture.
    Rainfed fields dry out during Mediterranean summer (Jun to Sep);
    irrigated fields maintain elevated NDVI and soil moisture signal.
    Basis: Bazzi et al. (2019, Remote Sensing); Dari et al. (2022,
    Remote Sensing of Environment); Peña-Arancibia et al. (2014,
    Agricultural Water Management).

    SOWING DATE: harmonic phase angle of annual NDVI cycle (atan2 of
    sin1/cos1 Fourier coefficients). Phenological onset from harmonics
    is well-validated for cereal sowing detection in Mediterranean systems.
    Basis: Boschetti et al. (2009, Int. J. Remote Sensing); Vrieling et al.
    (2011, Remote Sensing); Brown et al. (2012, Remote Sensing of Environment).

    COVER CROPPING: fallow-window NDVI above threshold with irrigation
    exclusion mask. Binary discrimination of vegetated vs bare fallow
    follows established bare soil / cover vegetation indices.
    Basis: Witmer et al. (2021, Remote Sensing of Environment);
    Blickensdörfer et al. (2022, Remote Sensing of Environment);
    Pittman et al. (2010, Remote Sensing of Environment).

    FERTILISATION: NDVI harmonic trend slope (c1) combined with peak
    growing-season NDVI. Nitrogen availability drives early-season
    greenup rate and peak canopy density. This is the weakest proxy
    due to a circularity risk (proxy and outcomes share NDVI features);
    E-value sensitivity analysis is mandatory for all fertilisation results.
    Basis: Clevers and Gitelson (2013, Int. J. Applied Earth Observation);
    Jin et al. (2017, Remote Sensing); Delegido et al. (2011, Agronomy).

    CROP ROTATION: inter-annual standard deviation of peak-season NDVI.
    Year-to-year spectral dissimilarity indicates crop type change.
    This is a noisy proxy; a stronger alternative is multi-year supervised
    crop-type classification from Sentinel-2 (planned for next phase).
    Basis: Müller et al. (2021, Remote Sensing of Environment);
    Griffiths et al. (2019, Remote Sensing of Environment).

All proxies feed both the DML treatment model (first-stage residualisation)
and the pre-estimation overlap diagnostics. Where a proxy has a weak or
ambiguous surface signature, residual-bias analyses are essential.

Usage:
    import ee
    from treatment import build_treatment_stack

    ee.Initialize(project="enfield-eos")
    treatments = build_treatment_stack(s2_collection, s1_collection, season=2021)
    print(treatments.bandNames().getInfo())
"""

import ee
import math
from config import SEASONS

# ---------------------------------------------------------------------------
# Safe collection reduction helpers
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Safe collection reduction helpers
# ---------------------------------------------------------------------------
# GEE raises "Image.X: Got 0 and 1 bands" when reducing an empty
# ImageCollection. These helpers guard against that by returning a
# constant fallback image when the collection has no valid observations.

def _safe_mean(collection, band, fill=0.0):
    img = collection.select(band).mean()
    return ee.Image(ee.Algorithms.If(
        collection.size().gt(0),
        img,
        ee.Image.constant(fill).rename(band).toFloat()
    ))

def _safe_max(collection, band, fill=0.0):
    img = collection.select(band).max()
    return ee.Image(ee.Algorithms.If(
        collection.size().gt(0),
        img,
        ee.Image.constant(fill).rename(band).toFloat()
    ))


# ---------------------------------------------------------------------------
# AOI-relative normalisation
# ---------------------------------------------------------------------------
# Fixed-scale proxies use constants calibrated on Cyprus (e.g. trend / 0.3,
# fallow NDVI threshold 0.2), which can saturate elsewhere. With
# AOI_RELATIVE_PROXIES each proxy is instead stretched to its within-AOI
# 2nd-98th percentile range, i.e. a relative-intensity measure.
#
# The Paphos analysis uses the fixed-scale proxies:
#   AGRI_AOI_RELATIVE_PROXIES=0   (default 1 = AOI-relative)
import os as _os
AOI_RELATIVE_PROXIES = _os.environ.get("AGRI_AOI_RELATIVE_PROXIES", "1").strip().lower() not in ("0", "false", "no")

NORM_PCTILES   = [2, 98]     # robust stretch bounds
NORM_MAX_PIX   = 1e13

def _aoi_relative(img, band, aoi, scale, lo=None, hi=None, fallback=0.5):
    """
    Percentile-stretch a single-band image to [0, 1] within the AOI.

    Statistics are computed once per image over the AOI at `scale`. If the
    band is constant across the AOI (p_lo == p_hi) the stretch is undefined;
    the image is then returned as a constant `fallback` so downstream code
    still runs, and the degeneracy shows up honestly in the diagnostics as
    a no-variance treatment rather than as a silent zero.
    """
    lo = NORM_PCTILES[0] if lo is None else lo
    hi = NORM_PCTILES[1] if hi is None else hi

    stats = img.select(band).reduceRegion(
        reducer   = ee.Reducer.percentile([lo, hi]),
        geometry  = aoi,
        scale     = max(float(scale), 250.0),
        maxPixels = NORM_MAX_PIX,
        bestEffort= True,
        tileScale = 4,
    )
    # reduceRegion returns null for an empty region. ee.Algorithms.IsEqual
    # returns a ComputedObject without .Not(), which crashed v1.1.0 with an
    # AttributeError; firstNonNull absorbs the null server-side instead.
    p_lo = ee.Number(ee.List([stats.get(f"{band}_p{lo}"), 0])
                       .reduce(ee.Reducer.firstNonNull()))
    p_hi = ee.Number(ee.List([stats.get(f"{band}_p{hi}"), 0])
                       .reduce(ee.Reducer.firstNonNull()))

    span = p_hi.subtract(p_lo)
    ok   = span.abs().gt(1e-12)

    stretched = img.select(band).subtract(
        ee.Image.constant(p_lo)
    ).divide(
        ee.Image.constant(ee.Number(ee.Algorithms.If(ok, span, 1)))
    ).clamp(0, 1)

    return ee.Image(ee.Algorithms.If(
        ok,
        stretched,
        ee.Image.constant(fallback).toFloat(),
    )).rename(band)



# ---------------------------------------------------------------------------
# Irrigation proxy
# ---------------------------------------------------------------------------
# Principle: rainfed fields dry out during the Mediterranean summer
# (Jun to Sep). Irrigated fields maintain elevated NDVI and soil moisture.
# We compare dry-season mean NDVI/LSWI to the full-season mean: 
# a large ratio indicates active irrigation.
# S1 VH backscatter supports the signal: wet soil stays elevated in VH.

def _irrigation_proxy(s2, s1, season, aoi=None, scale=100):
    """
    Continuous irrigation proxy [0, 1]: ratio of dry-season to
    full-season mean NDVI, smoothed against S1 VH soil moisture signal.

    Parameters
    ----------
    s2 : ee.ImageCollection
        Cloud-masked S2 collection with NDVI and LSWI bands.
    s1 : ee.ImageCollection
        Preprocessed S1 collection with VH band.
    season : dict
        {"start": "YYYY-MM-DD", "end": "YYYY-MM-DD"}

    Returns
    -------
    ee.Image
        Single-band image 'irrigation_proxy' in [0, 1].
        Values near 1 indicate likely irrigation.
    """
    season_start = season["start"]
    season_end   = season["end"]

    # Extract year from season start to define dry window
    year = ee.Date(season_start).get("year")
    dry_start = ee.Date.fromYMD(year, 6, 1)
    dry_end   = ee.Date.fromYMD(year, 9, 30)

    # Full season NDVI mean
    ndvi_full = _safe_mean(s2.filterDate(season_start, season_end), "NDVI", 0.0)

    # Dry season NDVI mean
    ndvi_dry = _safe_mean(s2.filterDate(dry_start, dry_end), "NDVI", 0.0)

    # Dry-to-full ratio: high → field stays green through summer
    ndvi_ratio = ndvi_dry.divide(ndvi_full.add(1e-6))

    # S1 VH dry-season mean (soil moisture support signal)
    vh_dry = _safe_mean(s1.filterDate(dry_start, dry_end), "VH", -20.0)

    # Normalise VH to [0, 1] using fixed dB range typical for cropland
    # VH cropland range: roughly -25 dB (dry bare) to -10 dB (wet/vegetated)
    vh_norm = (vh_dry.add(25).divide(15)
                     .clamp(0, 1))

    # Combine optical and SAR signals (equal weight)
    irrigation = (ndvi_ratio.multiply(0.6)
                             .add(vh_norm.multiply(0.4))
                             .rename("irrigation_proxy"))

    irrigation = irrigation.clamp(0, 1)
    if AOI_RELATIVE_PROXIES and aoi is not None:
        irrigation = _aoi_relative(irrigation, "irrigation_proxy", aoi, scale)
    return irrigation


# ---------------------------------------------------------------------------
# Sowing date proxy
# ---------------------------------------------------------------------------
# Principle: sowing date determines the trajectory of early-season NDVI.
# We estimate it as the day of year at which NDVI first crosses a
# threshold above the pre-season baseline: i.e. greenup onset.
# Derived from the harmonic phase (sin1/cos1 coefficients) for efficiency:
# phase = atan2(sin1, cos1) → convert to day-of-year.

def _sowing_date_proxy(coef_img, band="NDVI", aoi=None, scale=100):
    """
    Sowing date proxy from harmonic phase of annual cycle.

    Phase is converted from radians to day-of-year (1-365).
    Earlier sowing (smaller DOY) = earlier greenup.

    Parameters
    ----------
    coef_img : ee.Image
        Output of harmonics.fit_harmonics(): must contain
        {band}_cos1 and {band}_sin1 bands.
    band : str
        Index band to use for greenup detection. Default 'NDVI'.

    Returns
    -------
    ee.Image
        Single-band image 'sowing_doy' in [1, 365].
    """
    cos1 = coef_img.select(f"{band}_cos1")
    sin1 = coef_img.select(f"{band}_sin1")

    # Phase in radians [-π, π]
    phase_rad = sin1.atan2(cos1)

    # Convert to day-of-year. atan2 gives the timing of the annual-harmonic
    # peak; the +π shift moves it by half a year, so the value is the timing
    # of the annual NDVI minimum, which precedes autumn sowing.
    doy = (phase_rad
           .add(math.pi)           # shift to [0, 2π]
           .divide(2 * math.pi)    # normalise to [0, 1]
           .multiply(365)          # scale to days
           .add(1)                 # 1-indexed
           .clamp(1, 365)
           .rename("sowing_doy"))

    # Sowing calendars differ by country (Cyprus autumn-sown cereal vs
    # Beauce or Konya). Normalising DOY within the AOI turns this into a
    # relative-earliness measure that carries variance in any region,
    # which is what the estimator needs; absolute DOY is preserved in the
    # raw proxy GeoTIFF for interpretation.
    if AOI_RELATIVE_PROXIES and aoi is not None:
        doy = _aoi_relative(doy, "sowing_doy", aoi, scale)

    return doy


# ---------------------------------------------------------------------------
# Cover cropping proxy
# ---------------------------------------------------------------------------
# Principle: cover crops are sown during the fallow window (Jul to Sep in
# Cyprus) and appear as low-to-moderate NDVI where bare soil is expected.
# We flag pixels where fallow-window NDVI exceeds a threshold above the
# bare soil baseline, while excluding pixels already classified as irrigated
# (which would also show summer greenness for a different reason).

COVER_CROP_NDVI_THRESH = 0.2   # absolute fallow NDVI (fixed-scale proxies)
COVER_CROP_REL_THRESH  = 0.5   # AOI-relative: above median fallow NDVI

def _cover_cropping_proxy(s2, irrigation_proxy, season, aoi=None, scale=100):
    """
    Binary cover cropping proxy: 1 where fallow-window NDVI suggests
    vegetative cover not explained by irrigation.

    Parameters
    ----------
    s2 : ee.ImageCollection
        Cloud-masked S2 collection with NDVI band.
    irrigation_proxy : ee.Image
        Output of _irrigation_proxy(): used to exclude irrigated pixels.
    season : dict
        {"start": "YYYY-MM-DD", "end": "YYYY-MM-DD"}

    Returns
    -------
    ee.Image
        Single-band binary image 'cover_crop_proxy' (0 or 1).
    """
    year = ee.Date(season["start"]).get("year")
    fallow_start = ee.Date.fromYMD(year, 7, 1)
    fallow_end   = ee.Date.fromYMD(year, 9, 30)

    ndvi_fallow = _safe_mean(s2.filterDate(fallow_start, fallow_end), "NDVI", 0.0)

    # Pixels green during fallow AND not already flagged as irrigated.
    # The fixed NDVI threshold (0.2) can classify every pixel the same way
    # in a greener or drier region; the AOI-relative option uses the AOI's
    # own fallow-NDVI distribution, which keeps the
    # "vegetated vs bare fallow" contrast meaningful anywhere.
    if AOI_RELATIVE_PROXIES and aoi is not None:
        ndvi_fallow_rel = _aoi_relative(
            ndvi_fallow.rename("ndvi_fallow"), "ndvi_fallow", aoi, scale)
        cover_mask = (ndvi_fallow_rel.gt(COVER_CROP_REL_THRESH)
                                     .And(irrigation_proxy.lt(0.5)))
    else:
        cover_mask = (ndvi_fallow.gt(COVER_CROP_NDVI_THRESH)
                                  .And(irrigation_proxy.lt(0.5)))

    return cover_mask.rename("cover_crop_proxy").toFloat()


# ---------------------------------------------------------------------------
# Fertilisation proxy
# ---------------------------------------------------------------------------
# Principle: nitrogen availability drives the rate of early-season greenup
# and the peak NDVI attained. We approximate it as the slope of NDVI
# increase from sowing to peak (c1 trend coefficient) combined with
# peak seasonal NDVI. This is a weak proxy: fertilisation lacks a
# strong direct surface signature: and should be accompanied by
# residual-bias sensitivity analysis in the DML stage.

def _fertilisation_proxy(coef_img, s2, season, aoi=None, scale=100):
    """
    Continuous fertilisation proxy: normalised combination of NDVI
    trend slope (c1) and peak growing-season NDVI.

    Parameters
    ----------
    coef_img : ee.Image
        Output of harmonics.fit_harmonics().
    s2 : ee.ImageCollection
        Cloud-masked S2 collection with NDVI band.
    season : dict
        {"start": "YYYY-MM-DD", "end": "YYYY-MM-DD"}

    Returns
    -------
    ee.Image
        Single-band image 'fertilisation_proxy' (unbounded, normalised
        to approximate [0, 1] over typical cropland ranges).
    """
    # Harmonic trend slope (c1): rate of change per year
    trend = coef_img.select("NDVI_c1")

    # Peak NDVI during growing season (Feb to May for winter cereals in Cyprus)
    year = ee.Date(season["start"]).get("year").add(1)
    peak_start = ee.Date.fromYMD(year, 2, 1)
    peak_end   = ee.Date.fromYMD(year, 5, 31)

    ndvi_peak = _safe_max(s2.filterDate(peak_start, peak_end), "NDVI", 0.0)

    # DEFINITION (single, authoritative: matches the report text):
    #   fertilisation_proxy = 0.5 * normalised(NDVI harmonic trend c1)
    #                       + 0.5 * normalised(peak-season NDVI max)
    #
    # Fixed scale: trend / 0.3 (calibrated on Cyprus). AOI-relative: both
    # halves are stretched against the AOI's own distribution.
    if AOI_RELATIVE_PROXIES and aoi is not None:
        trend_norm = _aoi_relative(trend.rename("trend"), "trend", aoi, scale)
        peak_norm  = _aoi_relative(ndvi_peak.rename("peak"), "peak", aoi, scale)
    else:
        trend_norm = trend.divide(0.3).clamp(0, 1)
        peak_norm  = ndvi_peak.clamp(0, 1)

    fertilisation = (trend_norm.multiply(0.5)
                                .add(peak_norm.multiply(0.5))
                                .rename("fertilisation_proxy"))

    return fertilisation.clamp(0, 1)


# ---------------------------------------------------------------------------
# Crop rotation proxy
# ---------------------------------------------------------------------------
# Principle: rotation is detected as inter-annual dissimilarity in
# peak-season NDVI trajectories. A field that looks very different
# year-on-year is likely rotating crops; a field with stable signatures
# is likely monoculture.
# We use the standard deviation of peak-season NDVI across years as
# a proxy for rotation intensity.

def _crop_rotation_proxy(s2, seasons, aoi=None, scale=100):
    """
    Continuous crop rotation proxy: standard deviation of peak-season
    NDVI across all available growing years.

    Higher values → greater inter-annual variability → likely rotation.

    Parameters
    ----------
    s2 : ee.ImageCollection
        Cloud-masked S2 collection with NDVI band.
    seasons : dict
        config.SEASONS dict: all years to compare.

    Returns
    -------
    ee.Image
        Single-band image 'rotation_proxy' (SD units, typically 0-0.3).
    """
    peak_ndvi_images = []

    for season in seasons.values():
        year = ee.Date(season["start"]).get("year").add(1)
        peak_start = ee.Date.fromYMD(year, 2, 1)
        peak_end   = ee.Date.fromYMD(year, 5, 31)

        peak = _safe_max(s2.filterDate(peak_start, peak_end), "NDVI", 0.0)
        peak_ndvi_images.append(peak)

    # Stack all peak-NDVI images and compute per-pixel standard deviation
    peak_stack  = ee.ImageCollection(peak_ndvi_images)
    rotation_sd = peak_stack.reduce(ee.Reducer.stdDev()).rename("rotation_proxy")

    rotation = rotation_sd
    if AOI_RELATIVE_PROXIES and aoi is not None:
        rotation = _aoi_relative(rotation, "rotation_proxy", aoi, scale)
    return rotation


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def build_treatment_stack(s2, s1, coef_img, season_year, aoi=None, scale=100):
    """
    Build a single multi-band treatment proxy image for one growing season.

    Parameters
    ----------
    s2 : ee.ImageCollection
        Output of ingest.sentinel2.build_s2_collection().
    s1 : ee.ImageCollection
        Output of ingest.sentinel1.build_s1_collection().
    coef_img : ee.Image
        Output of harmonics.fit_harmonics(): used for sowing date
        and fertilisation proxies.
    season_year : int
        Target year key from config.SEASONS (e.g. 2021).
    aoi : ee.Geometry, optional
        Defaults to config.AOI.

    Returns
    -------
    ee.Image
        Five-band treatment proxy image:
        irrigation_proxy, sowing_doy, cover_crop_proxy,
        fertilisation_proxy, rotation_proxy.
    """
    if aoi is None: raise ValueError("aoi must be provided: pass cfg.aoi")
    season = SEASONS[season_year]

    irrigation    = _irrigation_proxy(s2, s1, season, aoi=aoi, scale=scale)
    sowing        = _sowing_date_proxy(coef_img, aoi=aoi, scale=scale)
    cover         = _cover_cropping_proxy(s2, irrigation, season,
                                          aoi=aoi, scale=scale)
    fertilisation = _fertilisation_proxy(coef_img, s2, season,
                                         aoi=aoi, scale=scale)
    rotation      = _crop_rotation_proxy(s2, SEASONS, aoi=aoi, scale=scale)

    stack = (ee.Image.cat([
                irrigation,
                sowing,
                cover,
                fertilisation,
                rotation,
             ])
             .clip(aoi)
             .set("season_year", season_year))

    return stack


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ee.Initialize(project="enfield-eos")

    from ingest.sentinel2 import build_s2_collection
    from ingest.sentinel1 import build_s1_collection
    from harmonics import fit_harmonics

    print("Building collections...")
    s2      = build_s2_collection()
    s1      = build_s1_collection()
    coef    = fit_harmonics(s2.merge(s1))

    print("Building treatment stack for 2021...")
    treatments = build_treatment_stack(s2, s1, coef, season_year=2021)

    bands = treatments.bandNames().getInfo()
    print(f"Treatment bands : {bands}")

    # Sample at a cultivated cell in the Paphos pilot area
    probe = ee.Geometry.Point([32.50, 34.76])
    sample  = (treatments
               .sample(region=probe, scale=100, numPixels=1)
               .first()
               .toDictionary()
               .getInfo())

    print("Proxy values at Paphos probe cell:")
    for k, v in sample.items():
        print(f"  {k:25s} : {v:.4f}")
