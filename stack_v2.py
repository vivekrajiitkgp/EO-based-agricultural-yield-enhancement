"""
stack_v2.py
-----------
Per-season export stack of pipeline v2 ("building blocks").

Earth Engine computes window composites, counts and radar event tallies;
the treatment and outcome proxies are assembled in Python
(dml/proxies.py). The band order is fixed by bands.v2_band_names().

Design rule (see bands.py): the adjustment-set harmonics are fitted on the
12 months that end before the pre-season summer, every treatment proxy is
measured in a window that ends before the outcome window starts, and the
outcomes come from the late season. Weather and static layers complete the
adjustment set. The stack also carries the v1 (legacy) proxies, prefix
'lg_', and the v1 full-period harmonics, prefix 'fp_', so the submitted
specification can be re-estimated on exactly the same rows.

Masked pixels are written as NODATA (-9999) and converted to NaN by
prepare_dml_input.py, so missing values are explicit in the table.
"""

import ee

from bands import (V2_BANDS, SEASON_MONTHS, PREV_EARLY_MONTHS, ONSET_DELTAS,
                   ONSET_CENSOR_DAY, LEGACY_HARMONIC_BANDS)
from config import SEASONS, window_dates
from harmonics import fit_harmonics_window
from ingest.climate import build_climate_covariates
from ingest.s1_events import window_counts

NODATA = -9999.0

S2_SERIES = ["NDVI", "EVI", "NDWI", "LSWI"]
S1_SERIES = ["VV", "VH", "VV_VH_ratio"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _masked(name):
    return ee.Image.constant(0).toFloat().updateMask(ee.Image.constant(0)).rename(name)


def _reduce(col, band, how, name):
    """Masked (not zero) when the window has no observations."""
    c = col.select(band)
    red = {"median": c.median(), "max": c.max(), "mean": c.mean()}[how]
    return ee.Image(ee.Algorithms.If(c.size().gt(0), red, _masked(band))).rename(name)


def _count(col, band, name):
    c = col.select(band)
    return ee.Image(ee.Algorithms.If(
        c.size().gt(0), c.count(), ee.Image.constant(0))).unmask(0).toFloat().rename(name)


def _month_window(year, month):
    s = f"{year:04d}-{month:02d}-01"
    ny, nm = (year + 1, 1) if month == 12 else (year, month + 1)
    return s, f"{ny:04d}-{nm:02d}-01"


def _season_month_year(season_year, month):
    return season_year if month >= 7 else season_year + 1


# ---------------------------------------------------------------------------
# Components
# ---------------------------------------------------------------------------

def pre_season_harmonics(s2, s1, aoi, season_year):
    """42 harmonic coefficients fitted on [1 Jul Y-1, 1 Jul Y)."""
    s, e = window_dates(season_year, "pre")
    c2 = fit_harmonics_window(s2, S2_SERIES, aoi, s, e, "pre_")
    c1 = fit_harmonics_window(s1, S1_SERIES, aoi, s, e, "pre_")
    return c2.addBands(c1)


def phenology_blocks(s2, s1, season_year):
    out = []
    # monthly NDVI medians of the current season
    for m in SEASON_MONTHS:
        s, e = _month_window(_season_month_year(season_year, m), m)
        out.append(_reduce(s2.filterDate(s, e), "NDVI", "median", f"ndvi_m{m:02d}"))
    # early-season months of the previous season (rotation proxy)
    for m in PREV_EARLY_MONTHS:
        s, e = _month_window(_season_month_year(season_year - 1, m), m)
        out.append(_reduce(s2.filterDate(s, e), "NDVI", "median", f"pndvi_m{m:02d}"))

    # pre-season summer: optical and radar vegetation presence
    s, e = window_dates(season_year, "summer")
    out.append(_reduce(s2.filterDate(s, e), "NDVI", "median", "ndvi_summer"))
    out.append(_reduce(s1.filterDate(s, e), "VV_VH_ratio", "median", "vhvv_summer")
               .multiply(-1).rename("vhvv_summer"))          # VH minus VV (dB)

    # outcome window
    s, e = window_dates(season_year, "peak")
    peak = s2.filterDate(s, e)
    out.append(_reduce(peak, "EVI", "max", "evi_peak"))
    out.append(_count(peak, "EVI", "n_peak"))
    s, e = window_dates(season_year, "late")
    out.append(_count(s2.filterDate(s, e), "NDVI", "n_late"))
    s, e = window_dates(season_year, "greenup_base")
    out.append(_reduce(s2.filterDate(s, e), "NDVI", "median", "ndvi_gb"))

    # canopy nitrogen-status window
    s, e = window_dates(season_year, "fert")
    fert = s2.filterDate(s, e)
    out.append(_reduce(fert, "NDVI", "median", "ndvi_fert"))
    out.append(_reduce(fert, "NDRE", "median", "ndre_fert"))
    out.append(_count(fert, "NDVI", "n_fert"))

    out.extend(onset_blocks(s2, season_year))
    return ee.Image.cat(out)


def onset_blocks(s2, season_year):
    """
    Green-up onset (sowing proxy): days from 1 October to the first early-
    window acquisition whose NDVI exceeds the autumn baseline (5th
    percentile, Sep to Nov) by delta. Never crossed before 15 February ->
    ONSET_CENSOR_DAY. Only early-window data are used, so the proxy does
    not see the outcome window.
    """
    bs, be = window_dates(season_year, "onset_base")
    es, ee_ = window_dates(season_year, "early")
    base_col = s2.filterDate(bs, be).select("NDVI")
    base = ee.Image(ee.Algorithms.If(
        base_col.size().gt(0),
        base_col.reduce(ee.Reducer.percentile([5])),
        _masked("NDVI_p5"))).rename("onset_base")

    early = s2.filterDate(es, ee_).select("NDVI")
    out = [base, _count(early, "NDVI", "n_early")]
    t0 = ee.Date(es)
    for d in ONSET_DELTAS:
        thr = base.add(d)

        def _day(img, thr=thr):
            day = ee.Date(img.date()).difference(t0, "day")
            return (ee.Image.constant(day).toFloat()
                      .updateMask(img.select("NDVI").gte(thr))
                      .rename("onset"))

        first = ee.Image(ee.Algorithms.If(
            early.size().gt(0), early.map(_day).min(), _masked("onset")))
        name = f"onset_d{int(round(d * 100)):02d}"
        out.append(first.unmask(ONSET_CENSOR_DAY)
                        .updateMask(base.mask())
                        .rename(name))
    return out


def radar_event_blocks(s1_pairs, season_year):
    out = []
    for w in ("summer", "early"):
        s, e = window_dates(season_year, w)
        out.append(window_counts(s1_pairs, s, e, w))
    return ee.Image.cat(out)


def legacy_compat_blocks(s2, s1, coef_fp, season_year):
    """
    The v1 proxies with fixed constants (AGRI_AOI_RELATIVE_PROXIES=0), as in
    the submitted manuscript. coef_fp carries UNPREFIXED legacy harmonic
    names (NDVI_c1, ...), which the v1 functions expect.
    """
    import treatment as T1
    import outcome as O1
    season = SEASONS[season_year]
    irr = T1._irrigation_proxy(s2, s1, season, aoi=None)
    bands = [
        irr,
        T1._sowing_date_proxy(coef_fp, aoi=None),
        T1._cover_cropping_proxy(s2, irr, season, aoi=None),
        T1._fertilisation_proxy(coef_fp, s2, season, aoi=None),
        T1._crop_rotation_proxy(s2, SEASONS, aoi=None),
        O1._peak_evi(s2, season),
        O1._season_ndvi_integral(s2, season),
        O1._greenup_rate(coef_fp),
    ]
    names = ["irrigation_proxy", "sowing_doy", "cover_crop_proxy",
             "fertilisation_proxy", "rotation_proxy",
             "peak_evi", "ndvi_integral", "greenup_rate"]
    return ee.Image.cat(bands).select(names, [f"lg_{n}" for n in names])


def terrain(aoi):
    dem = ee.Image("USGS/SRTMGL1_003").clip(aoi)
    t = ee.Terrain.products(dem)
    return t.select(["elevation", "slope", "aspect"])


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def build_v2_stack(s2, s1, s1_pairs, coef_fp, soil_img, landcover_img,
                   season_year, aoi, crs, scale_m):
    """
    Assemble the v2 export image for one season (bands.V2_BANDS order).

    coef_fp : legacy full-period harmonics with unprefixed names; exported
              with the 'fp_' prefix for the legacy adjustment set.
    landcover_img : output of ingest.landcover.build_landcover_fractions
                    (static, computed once).
    """
    parts = [
        pre_season_harmonics(s2, s1, aoi, season_year),
        phenology_blocks(s2, s1, season_year),
        radar_event_blocks(s1_pairs, season_year),
        build_climate_covariates(aoi, season_year),
        landcover_img,
        soil_img.reproject(crs=crs, scale=scale_m),
        terrain(aoi).reproject(crs=crs, scale=scale_m),
        legacy_compat_blocks(s2, s1, coef_fp, season_year),
        coef_fp.select(LEGACY_HARMONIC_BANDS,
                       [f"fp_{b}" for b in LEGACY_HARMONIC_BANDS]),
        ee.Image.pixelLonLat().select(["longitude", "latitude"]),
    ]
    stack = (ee.Image.cat(parts)
               .select(V2_BANDS)
               .clip(aoi)
               .unmask(NODATA)
               .toFloat()
               .set("season_year", season_year)
               .set("pipeline_version", "2"))
    return stack
