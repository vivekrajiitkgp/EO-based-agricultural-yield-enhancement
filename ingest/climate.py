"""
ingest/climate.py
-----------------
Season-specific weather covariates for the adjustment set of pipeline v2.

Weather is a common cause of management decisions (when to sow, whether to
irrigate) and of crop growth, and it is not affected by management, so it
can be adjusted for even when it is measured during the season. Pipeline v1
ingested CHIRPS and ERA5 but did not use them; v2 summarises them for the
same calendar windows as the proxies (bands.CALENDAR):

    prcp_{summer,early,late}   CHIRPS precipitation total (mm)
    tmean_{early,late}         ERA5-Land mean 2 m temperature (deg C)
    tmax_late                  ERA5-Land mean daily maximum (deg C), heat during grain fill
    gdd_{early,late}           growing degree days, base 0 deg C (deg C day)
    pet_{early,late}           Hargreaves-Samani reference ET (mm), FAO-56 Ra
    cwb_{early,late}           climatic water balance prcp - pet (mm)
    swvl1_sep                  ERA5-Land top-layer soil moisture in September (m3/m3),
                               antecedent water status at sowing

ERA5-Land DAILY_AGGR is used directly (one image per day), which is far
cheaper than aggregating the hourly product as pipeline v1 did.

Native resolutions are coarse (CHIRPS 0.05 deg, ERA5-Land 0.1 deg), so
within a small AOI these variables mostly vary between seasons; together
with the season indicators they absorb season-level weather shocks that are
shared by treatment proxies and outcomes.
"""

import math
import ee

from config import CHIRPS_DAILY, ERA5_LAND_DAILY, window_dates

_K = 273.15
_GSC = 0.0820            # solar constant, MJ m-2 min-1 (FAO-56)


def _era5(aoi, start, end):
    return (ee.ImageCollection(ERA5_LAND_DAILY)
              .filterBounds(aoi)
              .filterDate(start, end)
              .select(["temperature_2m", "temperature_2m_min",
                       "temperature_2m_max", "volumetric_soil_water_layer_1"]))


def _hargreaves(img):
    """
    Daily Hargreaves-Samani reference evapotranspiration (mm/day):
        ET0 = 0.0023 * 0.408 * Ra * (Tmean + 17.8) * sqrt(Tmax - Tmin)
    with extraterrestrial radiation Ra (MJ m-2 day-1) from FAO-56 eq. 21,
    computed per pixel from latitude and day of year.
    """
    tmean = img.select("temperature_2m").subtract(_K)
    tmin = img.select("temperature_2m_min").subtract(_K)
    tmax = img.select("temperature_2m_max").subtract(_K)

    doy = img.date().getRelative("day", "year").add(1)
    b = doy.multiply(2 * math.pi / 365.0)
    dr = b.cos().multiply(0.033).add(1)
    decl = b.subtract(1.39).sin().multiply(0.409)

    phi = ee.Image.pixelLonLat().select("latitude").multiply(math.pi / 180.0)
    ws = phi.tan().multiply(ee.Image.constant(decl).tan()).multiply(-1).clamp(-1, 1).acos()
    ra = (ws.multiply(phi.sin()).multiply(ee.Image.constant(decl).sin())
            .add(phi.cos().multiply(ee.Image.constant(decl).cos()).multiply(ws.sin()))
            .multiply(ee.Image.constant(dr))
            .multiply(24 * 60 / math.pi * _GSC))

    et0 = (ra.multiply(0.408)
             .multiply(tmean.add(17.8))
             .multiply(tmax.subtract(tmin).max(0).sqrt())
             .multiply(0.0023)
             .max(0)
             .rename("pet"))
    gdd = tmean.max(0).rename("gdd")
    return (et0.addBands(gdd)
               .addBands(tmean.rename("tmean"))
               .addBands(tmax.rename("tmax"))
               .copyProperties(img, ["system:time_start"]))


def _safe(col_img, col, name, fill=None):
    if fill is None:
        return ee.Image(ee.Algorithms.If(col.size().gt(0), col_img,
                                         ee.Image.constant(0).updateMask(0))).rename(name)
    return ee.Image(ee.Algorithms.If(col.size().gt(0), col_img,
                                     ee.Image.constant(fill))).rename(name)


def build_climate_covariates(aoi, season_year):
    """
    Weather covariates for one season, as a 13-band image (bands.CLIMATE_BANDS).
    Missing products give masked bands, which are imputed downstream.
    """
    out = []

    chirps = ee.ImageCollection(CHIRPS_DAILY).filterBounds(aoi).select("precipitation")
    # "late" weather covers the whole outcome period [15 Feb, 1 Jul)
    win = {"summer": "summer", "early": "early", "late": "late_clim"}
    for w in ("summer", "early", "late"):
        s, e = window_dates(season_year, win[w])
        col = chirps.filterDate(s, e)
        out.append(_safe(col.sum(), col, f"prcp_{w}"))

    for w in ("early", "late"):
        s, e = window_dates(season_year, win[w])
        daily = _era5(aoi, s, e).map(_hargreaves)
        out.append(_safe(daily.select("tmean").mean(), daily, f"tmean_{w}"))
        if w == "late":
            out.append(_safe(daily.select("tmax").mean(), daily, "tmax_late"))
        out.append(_safe(daily.select("gdd").sum(), daily, f"gdd_{w}"))
        out.append(_safe(daily.select("pet").sum(), daily, f"pet_{w}"))

    img = ee.Image.cat(out)
    for w in ("early", "late"):
        img = img.addBands(img.select(f"prcp_{w}")
                              .subtract(img.select(f"pet_{w}"))
                              .rename(f"cwb_{w}"))

    sep_s = f"{season_year:04d}-09-01"
    sep_e = f"{season_year:04d}-10-01"
    sm = _era5(aoi, sep_s, sep_e).select("volumetric_soil_water_layer_1")
    img = img.addBands(_safe(sm.mean(), sm, "swvl1_sep"))

    order = ["prcp_summer", "prcp_early", "prcp_late",
             "tmean_early", "tmean_late", "tmax_late",
             "gdd_early", "gdd_late", "pet_early", "pet_late",
             "cwb_early", "cwb_late", "swvl1_sep"]
    return img.select(order).toFloat()
