"""
ingest/rainfall.py
------------------
Rainfall ingestion for the Cyprus Agricultural Causal ML Pipeline.

Merges two complementary sources:
    CHIRPS v2.0  — daily precipitation, 0.05° (~5 km), 1981–present
                   high spatial detail, good for field-scale analysis
    ERA5         — hourly reanalysis, ~31 km, global
                   provides temperature and PET alongside precipitation,
                   useful for water-balance covariates in the DML stack

Output bands per image:
    precip_chirps   — CHIRPS daily precipitation (mm/day)
    precip_era5     — ERA5 total precipitation (mm/day, converted from m)
    temp_max        — ERA5 daily maximum 2m temperature (°C)
    temp_min        — ERA5 daily minimum 2m temperature (°C)
    pet             — Hargreaves potential evapotranspiration (mm/day)
                      derived from ERA5 temperature + extraterrestrial radiation

All bands feed into the harmonics model alongside the S1/S2 indices.

Usage:
    import ee
    from ingest.rainfall import build_rainfall_collection

    ee.Initialize(project="enfield-eos")
    rain = build_rainfall_collection()
    print(rain.size().getInfo())
"""

import ee
from config import START_DATE, END_DATE


# ---------------------------------------------------------------------------
# CHIRPS daily precipitation
# ---------------------------------------------------------------------------

def _build_chirps(aoi, start, end):
    """
    Load CHIRPS v2.0 daily precipitation clipped to AOI.
    Band renamed from 'precipitation' to 'precip_chirps' for clarity.
    """
    return (ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")
              .filterBounds(aoi)
              .filterDate(start, end)
              .select(["precipitation"], ["precip_chirps"]))


# ---------------------------------------------------------------------------
# ERA5 daily aggregates
# ---------------------------------------------------------------------------

def _era5_day_from_hourly(date):
    """
    Aggregate ERA5 hourly images to daily:
        - total precipitation  (sum of hourly, convert m → mm)
        - max 2m temperature   (max of hourly, convert K → °C)
        - min 2m temperature   (min of hourly, convert K → °C)

    Returns a single ee.Image for the given date with bands:
        precip_era5, temp_max, temp_min
    """
    date    = ee.Date(date)
    next_d  = date.advance(1, "day")

    hourly = (ee.ImageCollection("ECMWF/ERA5_LAND/HOURLY")
                .filterDate(date, next_d)
                .select([
                    "total_precipitation_hourly",
                    "temperature_2m",
                ]))

    precip = (hourly.select("total_precipitation_hourly")
                    .sum()
                    .multiply(1000)       # m → mm
                    .rename("precip_era5"))

    temp_max = (hourly.select("temperature_2m")
                      .max()
                      .subtract(273.15)  # K → °C
                      .rename("temp_max"))

    temp_min = (hourly.select("temperature_2m")
                      .min()
                      .subtract(273.15)
                      .rename("temp_min"))

    return (precip
            .addBands(temp_max)
            .addBands(temp_min)
            .set("system:time_start", date.millis()))


def _build_era5_daily(aoi, start, end):
    """
    Build a daily ERA5 ImageCollection over the date range.
    Uses ee.List of dates mapped to _era5_day_from_hourly().
    """
    n_days = ee.Date(end).difference(ee.Date(start), "day").int()
    dates  = ee.List.sequence(0, n_days.subtract(1)).map(
        lambda d: ee.Date(start).advance(d, "day")
    )
    daily = ee.ImageCollection(dates.map(_era5_day_from_hourly))
    return daily.filterBounds(aoi)


# ---------------------------------------------------------------------------
# Hargreaves PET
# ---------------------------------------------------------------------------

def _add_pet(img):
    """
    Estimate daily potential evapotranspiration (PET) using the
    Hargreaves-Samani equation — requires only Tmax, Tmin, and Ra.

    PET = 0.0023 × Ra × (Tmean + 17.8) × (Tmax - Tmin)^0.5

    Ra (extraterrestrial radiation) is approximated from day-of-year
    and latitude using a simplified sinusoidal model. This avoids
    the need for solar radiation data while remaining suitable for
    Mediterranean semi-arid conditions.

    Units: mm/day
    """
    t_max  = img.select("temp_max")
    t_min  = img.select("temp_min")
    t_mean = t_max.add(t_min).divide(2)
    t_range = t_max.subtract(t_min)

    # Day of year (1–365) → extraterrestrial radiation approximation
    doy = img.date().getRelative("day", "year").add(1)
    # Ra ≈ 12 × (1 + 0.033 × cos(2π/365 × doy)) — simplified Allen et al. 1998
    ra = (ee.Image.constant(doy)
            .multiply(2 * 3.14159265 / 365)
            .cos()
            .multiply(0.033)
            .add(1)
            .multiply(12))

    pet = (ra
           .multiply(t_mean.add(17.8))
           .multiply(t_range.pow(0.5))
           .multiply(0.0023)
           .rename("pet"))

    return img.addBands(pet)


# ---------------------------------------------------------------------------
# Merge CHIRPS + ERA5
# ---------------------------------------------------------------------------

def _merge_chirps_era5(chirps, era5):
    """
    Join CHIRPS and ERA5 daily collections on date, then merge bands.
    Uses a saveFirst join on the 'system:time_start' day string.
    """
    # Normalise both collections to a day-string property for joining
    def _set_day(img):
        day = img.date().format("YYYY-MM-dd")
        return img.set("day", day)

    chirps = chirps.map(_set_day)
    era5   = era5.map(_set_day)

    join      = ee.Join.saveFirst("era5_match")
    condition = ee.Filter.equals(leftField="day", rightField="day")
    joined    = join.apply(chirps, era5, condition)

    def _combine(img):
        img      = ee.Image(img)
        era5_img = ee.Image(img.get("era5_match"))
        return img.addBands(era5_img)

    return ee.ImageCollection(joined.map(_combine))


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def build_rainfall_collection(
    aoi=None,
    start=None,
    end=None,
    add_pet=True,
):
    """
    Build a merged CHIRPS + ERA5 daily rainfall ImageCollection.

    Parameters
    ----------
    aoi : ee.Geometry, optional
        Area of interest. Defaults to config.AOI (Cyprus).
    start : str, optional
        Start date 'YYYY-MM-DD'. Defaults to config.START_DATE.
    end : str, optional
        End date 'YYYY-MM-DD'. Defaults to config.END_DATE.
    add_pet : bool
        If True, appends Hargreaves PET band. Default True.

    Returns
    -------
    ee.ImageCollection
        Daily images with bands: precip_chirps, precip_era5,
        temp_max, temp_min [+ pet].
    """
    if aoi is None: raise ValueError("aoi must be provided — pass cfg.aoi")
    start = start or START_DATE
    end   = end   or END_DATE

    chirps = _build_chirps(aoi, start, end)
    era5   = _build_era5_daily(aoi, start, end)

    collection = _merge_chirps_era5(chirps, era5)

    if add_pet:
        collection = collection.map(_add_pet)

    return collection


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ee.Initialize(project="enfield-eos")

    rain = build_rainfall_collection()

    count = rain.size().getInfo()
    print(f"Days in collection   : {count}")

    sample = rain.first()
    bands  = sample.bandNames().getInfo()
    print(f"Bands in first image : {bands}")

    dates = (rain.aggregate_array("system:time_start")
                 .map(lambda t: ee.Date(t).format("YYYY-MM-dd"))
                 .getInfo())
    print(f"First date : {dates[0]}")
    print(f"Last date  : {dates[-1]}")
