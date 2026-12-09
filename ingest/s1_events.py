"""
ingest/s1_events.py
-------------------
Sentinel-1 surface-wetting events, the radar basis of the v2 irrigation
proxy.

An irrigation application wets the soil surface and raises C-band VV
backscatter by several decibels between two acquisitions. Rainfall does the
same, so an increase is counted as a candidate irrigation event only when
CHIRPS reports less than WETTING_RAIN_MAX_MM of rain over the interval
between the two acquisitions. Consecutive acquisitions are paired within the
same relative orbit, so the viewing geometry is identical (Bazzi et al.
2019; Le Page et al. 2020 use the same principle at plot scale).

For each pair this module returns per-pixel indicators:

    s1_valid   1 when the pair is usable (both acquisitions valid and the
               interval rain-free), else 0
    s1_wet{k}  1 when the pair is usable and VV rose by at least k dB

Summing these over a calendar window gives counts; the irrigation proxy is
built in Python as events / valid pairs (dml/proxies.py), so the dB
threshold can be varied in the sensitivity analysis without a new export.

The indicators use radar and rainfall only. No optical observation enters,
so the irrigation proxy shares no measurement with the vegetation outcomes.
"""

import ee

from bands import (WETTING_DB_THRESHOLDS, WETTING_RAIN_MAX_MM,
                   WETTING_MAX_GAP_DAYS)
from config import CHIRPS_DAILY

_DAY_MS = 86_400_000


def _event_bands():
    return ["s1_valid"] + [f"s1_wet{t}" for t in WETTING_DB_THRESHOLDS]


def build_wetting_pairs(s1, aoi, start, end,
                        thresholds=None, rain_max_mm=None,
                        max_gap_days=None):
    """
    Pair every Sentinel-1 acquisition with the previous acquisition of the
    same relative orbit (at most `max_gap_days` earlier) and return one
    indicator image per pair, time-stamped with the later acquisition.

    Parameters
    ----------
    s1 : ee.ImageCollection
        Output of ingest.sentinel1.build_s1_collection() (VV in dB).
    aoi : ee.Geometry
    start, end : str
        Range of the CHIRPS collection used for the rain screen.
    """
    thresholds = thresholds or WETTING_DB_THRESHOLDS
    rain_max_mm = WETTING_RAIN_MAX_MM if rain_max_mm is None else rain_max_mm
    max_gap_days = max_gap_days or WETTING_MAX_GAP_DAYS

    chirps = (ee.ImageCollection(CHIRPS_DAILY)
                .filterBounds(aoi)
                .filterDate(start, end)
                .select("precipitation"))

    s1v = s1.select("VV")

    match = ee.Filter.And(
        ee.Filter.equals(leftField="relativeOrbitNumber_start",
                         rightField="relativeOrbitNumber_start"),
        ee.Filter.greaterThan(leftField="system:time_start",
                              rightField="system:time_start"),
        ee.Filter.maxDifference(difference=max_gap_days * _DAY_MS,
                                leftField="system:time_start",
                                rightField="system:time_start"),
    )
    # saveAll with descending time order: the first match is the most recent
    # earlier acquisition. Images without a match (first of each orbit) are
    # dropped because outer=False.
    joined = ee.Join.saveAll(matchesKey="prevs", ordering="system:time_start",
                             ascending=False).apply(s1v, s1v, match)

    def _pair(img):
        img  = ee.Image(img)
        prev = ee.Image(ee.List(img.get("prevs")).get(0))
        dvv  = img.select("VV").subtract(prev.select("VV"))

        rain_col = chirps.filterDate(prev.date(), img.date())
        rain = ee.Image(ee.Algorithms.If(
            rain_col.size().gt(0),
            rain_col.sum(),
            ee.Image.constant(0))).rename("rain").unmask(0)

        valid = dvv.mask().gt(0).And(rain.lt(rain_max_mm)).unmask(0)
        bands = [valid.rename("s1_valid")]
        for t in thresholds:
            bands.append(dvv.gte(t).unmask(0).And(valid).rename(f"s1_wet{t}"))
        return (ee.Image.cat(bands).toFloat()
                  .set("system:time_start", img.get("system:time_start")))

    return ee.ImageCollection(joined.map(_pair))


def window_counts(pairs, start, end, suffix, thresholds=None):
    """
    Sum the pair indicators over [start, end). Returns bands
    s1v_{suffix} and s1w{k}_{suffix}. Zero when the window has no pairs.
    """
    thresholds = thresholds or WETTING_DB_THRESHOLDS
    names_in = _event_bands()
    names_out = [f"s1v_{suffix}"] + [f"s1w{t}_{suffix}" for t in thresholds]
    col = pairs.filterDate(start, end)
    zero = ee.Image.constant([0] * len(names_in)).rename(names_in).toFloat()
    total = ee.Image(ee.Algorithms.If(col.size().gt(0),
                                      col.select(names_in).sum(), zero))
    return total.select(names_in, names_out)
