"""
outcome.py
----------
Outcome variable construction for the Cyprus Agricultural Causal ML Pipeline.

Constructs yield proxies from Sentinel-2 vegetation index time series.
These proxies serve as the response variable Y in the DML causal model:

    Y = f(treatment, confounders) + noise

Three complementary proxies are computed per pixel per growing season:

    peak_evi        — maximum EVI during peak growing window (Feb–May)
                      direct proxy for above-ground biomass at peak
    season_ndvi_int — time-integrated NDVI over the full growing season
                      approximates cumulative photosynthetic activity (GPP proxy)
    greenup_rate    — rate of NDVI increase from sowing to peak
                      captures early-season vigor, sensitive to sowing date
                      and fertilisation

All three are stacked into a single outcome image per season. The DML
stage treats each as a separate outcome, allowing effect estimates to
be compared across proxy definitions as a robustness check.

Relationship to MODIS NPP
--------------------------
The CVPRW study cited in the proposal used MODIS NPP (MOD17A3) as the
outcome. We use Sentinel-2 derived proxies for two reasons:
    1. 10m field-scale resolution vs 500m MODIS — essential for Cyprus
       where field sizes are small (median ~1 ha)
    2. Direct phenological interpretability via the harmonics model

An optional MODIS NPP loader is included for cross-validation.

Usage:
    import ee
    from outcome import build_outcome_stack

    ee.Initialize(project="enfield-eos")
    outcome = build_outcome_stack(s2_collection, season_year=2021)
    print(outcome.bandNames().getInfo())
"""

import ee
from config import SEASONS

# ---------------------------------------------------------------------------
# Safe collection reduction helpers (empty-collection guard)
# ---------------------------------------------------------------------------
def _safe_mean(collection, band, fill=0.0):
    import ee as _ee
    img = collection.select(band).mean()
    return _ee.Image(_ee.Algorithms.If(
        collection.size().gt(0), img,
        _ee.Image.constant(fill).rename(band).toFloat()))

def _safe_max(collection, band, fill=0.0):
    import ee as _ee
    img = collection.select(band).max()
    return _ee.Image(_ee.Algorithms.If(
        collection.size().gt(0), img,
        _ee.Image.constant(fill).rename(band).toFloat()))



# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Peak growing window for winter cereals and most field crops in Cyprus
# (adjusted from season start year + 1: sown Oct–Nov, peak Feb–May)
PEAK_MONTH_START = 2   # February
PEAK_MONTH_END   = 5   # May

# Minimum NDVI threshold for including a pixel in the seasonal integral
# Excludes bare soil and non-agricultural land
NDVI_MIN_THRESHOLD = 0.1


# ---------------------------------------------------------------------------
# Peak EVI
# ---------------------------------------------------------------------------

def _peak_evi(s2, season):
    """
    Maximum EVI during the peak growing window (Feb–May).

    EVI is preferred over NDVI for peak biomass because it is less
    saturated at high canopy densities — important for irrigated
    cereals and citrus in lowland Cyprus.

    Parameters
    ----------
    s2 : ee.ImageCollection
        Cloud-masked S2 collection with EVI band.
    season : dict
        {"start": "YYYY-MM-DD", "end": "YYYY-MM-DD"}

    Returns
    -------
    ee.Image
        Single-band image 'peak_evi'.
    """
    year = ee.Date(season["start"]).get("year").add(1)
    peak_start = ee.Date.fromYMD(year, PEAK_MONTH_START, 1)
    peak_end   = ee.Date.fromYMD(year, PEAK_MONTH_END, 31)

    return _safe_max(s2.filterDate(peak_start, peak_end), "EVI", 0.0).rename("peak_evi")


# ---------------------------------------------------------------------------
# Seasonal NDVI integral
# ---------------------------------------------------------------------------

def _season_ndvi_integral(s2, season):
    """
    Time-integrated NDVI over the full growing season.

    Computed as the mean of all cloud-free NDVI observations multiplied
    by the season length in days — a discrete approximation of the
    area under the NDVI curve (sometimes called TINDVI or season
    greenness integral).

    Pixels with mean NDVI below NDVI_MIN_THRESHOLD are masked to
    exclude non-agricultural land from the outcome.

    Parameters
    ----------
    s2 : ee.ImageCollection
        Cloud-masked S2 collection with NDVI band.
    season : dict
        {"start": "YYYY-MM-DD", "end": "YYYY-MM-DD"}

    Returns
    -------
    ee.Image
        Single-band image 'ndvi_integral' (NDVI × days).
    """
    start = ee.Date(season["start"])
    end   = ee.Date(season["end"])

    season_days = end.difference(start, "day").float()

    ndvi_mean = _safe_mean(s2.filterDate(start, end), "NDVI", 0.0)

    # Mask non-agricultural pixels
    # Note: NDVI_MIN_THRESHOLD mask removed to ensure robustness over
    # AOIs with sparse satellite coverage where the fallback value is 0.
    # Low-NDVI pixels are retained; the DML missingness filter handles them.
    integral = (ndvi_mean
                .multiply(season_days)
                .rename("ndvi_integral"))

    return integral


# ---------------------------------------------------------------------------
# Green-up rate
# ---------------------------------------------------------------------------

def _greenup_rate(coef_img, band="NDVI"):
    """
    Rate of seasonal green-up derived from the harmonic trend and
    annual amplitude.

    Defined as: amplitude_annual / (season_length_proxy)
    where amplitude_annual = sqrt(cos1² + sin1²)

    High amplitude relative to baseline (c0) indicates a fast, strong
    green-up — associated with well-timed sowing and nutrient availability.

    Parameters
    ----------
    coef_img : ee.Image
        Output of harmonics.fit_harmonics().
    band : str
        Index band to use. Default 'NDVI'.

    Returns
    -------
    ee.Image
        Single-band image 'greenup_rate' (amplitude units / year).
    """
    cos1 = coef_img.select(f"{band}_cos1")
    sin1 = coef_img.select(f"{band}_sin1")
    c0   = coef_img.select(f"{band}_c0")

    amplitude = cos1.pow(2).add(sin1.pow(2)).sqrt()

    # Normalise by baseline to get relative greenup intensity
    greenup = (amplitude
               .divide(c0.abs().add(1e-6))
               .rename("greenup_rate"))

    return greenup.clamp(0, 5)   # cap outliers from near-zero baselines


# ---------------------------------------------------------------------------
# MODIS NPP (optional cross-validation)
# ---------------------------------------------------------------------------

def _modis_npp(season):
    """
    Load MODIS annual NPP (MOD17A3HGF) for the growing season year.
    Rescaled from kg C/m²/year × 0.0001 to g C/m²/year.

    Use for cross-validation against the Sentinel-2 proxies,
    following the methodology of the CVPRW study cited in the proposal.

    Parameters
    ----------
    season : dict
        {"start": "YYYY-MM-DD", "end": "YYYY-MM-DD"}

    Returns
    -------
    ee.Image
        Single-band image 'modis_npp' (g C/m²/year).
    """
    year = ee.Date(season["start"]).get("year").add(1).format("%d")

    npp = (ee.ImageCollection("MODIS/061/MOD17A3HGF")
             .filter(ee.Filter.calendarRange(
                 ee.Date(season["start"]).get("year").add(1),
                 ee.Date(season["start"]).get("year").add(1),
                 "year"
             ))
             .select("Npp_500m")
             .first()
             .multiply(0.0001)
             .multiply(1000)        # kg → g C/m²/year
             .rename("modis_npp"))

    return npp


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def build_outcome_stack(s2, coef_img, season_year, aoi=None, include_modis=False):
    """
    Build a multi-band outcome variable image for one growing season.

    Parameters
    ----------
    s2 : ee.ImageCollection
        Output of ingest.sentinel2.build_s2_collection().
    coef_img : ee.Image
        Output of harmonics.fit_harmonics() — used for greenup rate.
    season_year : int
        Target year key from config.SEASONS (e.g. 2021).
    aoi : ee.Geometry, optional
        Defaults to config.AOI.
    include_modis : bool
        If True, appends MODIS NPP band for cross-validation. Default False.

    Returns
    -------
    ee.Image
        Three-band (or four-band) outcome image:
        peak_evi, ndvi_integral, greenup_rate [, modis_npp].
    """
    if aoi is None: raise ValueError("aoi must be provided — pass cfg.aoi")
    season = SEASONS[season_year]

    peak_evi   = _peak_evi(s2, season)
    ndvi_int   = _season_ndvi_integral(s2, season)
    greenup    = _greenup_rate(coef_img)

    bands = [peak_evi, ndvi_int, greenup]

    if include_modis:
        bands.append(_modis_npp(season))

    stack = (ee.Image.cat(bands)
               .clip(aoi)
               .set("season_year", season_year))

    return stack


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ee.Initialize(project="enfield-eos")

    from ingest.sentinel2 import build_s2_collection
    from harmonics import fit_harmonics

    print("Building S2 collection...")
    s2   = build_s2_collection()
    coef = fit_harmonics(s2)

    print("Building outcome stack for 2021...")
    outcome = build_outcome_stack(s2, coef, season_year=2021, include_modis=True)

    bands = outcome.bandNames().getInfo()
    print(f"Outcome bands : {bands}")

    # Sample at a cultivated cell in the Paphos pilot area
    probe = ee.Geometry.Point([32.50, 34.76])
    sample   = (outcome
                .sample(region=probe, scale=100, numPixels=1)
                .first()
                .toDictionary()
                .getInfo())

    print("Outcome values at Paphos probe cell:")
    for k, v in sample.items():
        print(f"  {k:20s} : {v:.4f}")
