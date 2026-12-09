"""
bands.py
--------
Single source of truth for the exported band layout and the crop calendar.

This module has no Earth Engine dependency, so the Python estimation side
(prepare_dml_input.py, dml/*) can import it on machines without the
earthengine-api package.

Two export layouts exist:

* LEGACY_BANDS (61 bands, pipeline v1): the layout of the submitted
  manuscript. Harmonics fitted once over 2020-2023, treatment and outcome
  proxies computed in Earth Engine with fixed constants.

* v2_band_names() (pipeline v2, default): building blocks only. Earth Engine
  exports window composites, counts and radar event tallies; the treatment
  and outcome proxies are assembled in Python (dml/proxies.py), where every
  threshold can be varied without a new export. The v2 layout also carries
  the legacy proxies (prefix lg_) and the legacy full-period harmonics
  (prefix fp_), so the submitted specification can be re-estimated on
  exactly the same rows.

Temporal design of v2 (season year Y, sown in autumn of Y)
----------------------------------------------------------
    adjustment set      previous 12 mo.   [1 Jul Y-1, 1 Jul Y)    pre_* harmonics
    pre-season summer   fallow window     [1 Jul Y,   1 Oct Y)    cover crop, irrigation (part)
    early season        establishment     [1 Oct Y,   15 Feb Y+1) sowing onset, irrigation (part), rotation
    canopy-N window     tillering         [1 Jan Y+1, 15 Feb Y+1) fertilisation (CCCI)
    ---------------------------------------------------------------- 15 February
    green-up baseline                     [15 Feb,    15 Mar Y+1) green-up rate (start value)
    peak window                           [1 Mar,     1 Jun Y+1)  peak EVI, green-up (end value)
    integral window                       [1 Mar,     1 Jul Y+1)  NDVI integral

Every treatment window ends on 15 February at the latest, and every outcome
uses only acquisitions from 15 February onwards, so no Sentinel-2 image
enters both a treatment proxy and an outcome. Every harmonic covariate is
fitted on observations that end before the pre-season summer. Weather
covariates are exogenous to management and are summarised for the same
windows.
"""

# ---------------------------------------------------------------------------
# Calendar (month, day) boundaries with a year offset relative to Y.
# Intervals are half-open [start, end), matching ee.ImageCollection.filterDate.
# ---------------------------------------------------------------------------

CALENDAR = {
    "pre":          ((-1, 7, 1),  (0, 7, 1)),
    "summer":       ((0, 7, 1),   (0, 10, 1)),
    "early":        ((0, 10, 1),  (1, 2, 15)),
    "fert":         ((1, 1, 1),   (1, 2, 15)),
    "greenup_base": ((1, 2, 15),  (1, 3, 15)),
    "late":         ((1, 3, 1),   (1, 7, 1)),
    "peak":         ((1, 3, 1),   (1, 6, 1)),
    "late_clim":    ((1, 2, 15),  (1, 7, 1)),
    "onset_base":   ((0, 9, 1),   (0, 12, 1)),
}

# Monthly NDVI medians exported for the current season (calendar order).
# Only the late months (3-6) enter v2 outcomes; Oct to Jan feed the rotation
# proxy; February is exported for description only.
SEASON_MONTHS = [10, 11, 12, 1, 2, 3, 4, 5, 6]
# Early-season months used by the rotation proxy, for the current and the
# PREVIOUS season (all end before 15 February)
PREV_EARLY_MONTHS = [10, 11, 12, 1]
EARLY_MONTHS = [10, 11, 12, 1]
LATE_MONTHS = [3, 4, 5, 6]

# Days from 1 March to the middle of each late month, and the length of the
# integral window [1 Mar, 1 Jul)
LATE_MONTH_MIDDAY = {3: 15.5, 4: 46.0, 5: 76.5, 6: 107.0}
LATE_WINDOW_DAYS = 122.0
# Middle of the green-up baseline window [15 Feb, 15 Mar) relative to 1 March
GREENUP_BASE_DAY = 0.0

# Onset rule: first acquisition in the early window with NDVI above the
# autumn baseline (5th percentile, Sep to Nov) plus delta.
ONSET_DELTAS = [0.05, 0.10, 0.15]
ONSET_CENSOR_DAY = 137          # days from 1 Oct to 15 Feb (non-leap); value when never crossed

# Sentinel-1 wetting events: VV increase (dB) between consecutive acquisitions
# of the same relative orbit, counted only when CHIRPS rainfall over the
# interval is below WETTING_RAIN_MAX_MM.
WETTING_DB_THRESHOLDS = [2, 3, 4]
WETTING_RAIN_MAX_MM = 2.0
WETTING_MAX_GAP_DAYS = 13

# Harmonic regression terms (6 coefficients per series)
HARMONIC_COEFS = ["c0", "c1", "cos1", "sin1", "cos2", "sin2"]
HARMONIC_SERIES = ["NDVI", "EVI", "NDWI", "LSWI", "VV", "VH", "VV_VH_ratio"]


def _mm(m):
    return f"{m:02d}"


# ---------------------------------------------------------------------------
# Legacy layout (pipeline v1, 61 bands) - order fixed by stack.build_full_stack
# ---------------------------------------------------------------------------

LEGACY_HARMONIC_BANDS = [f"{s}_{c}" for s in HARMONIC_SERIES for c in HARMONIC_COEFS]
LEGACY_TREATMENTS = ["irrigation_proxy", "sowing_doy", "cover_crop_proxy",
                     "fertilisation_proxy", "rotation_proxy"]
LEGACY_OUTCOMES = ["peak_evi", "ndvi_integral", "greenup_rate"]
SOIL_BANDS = ["bdod", "cec", "clay", "sand", "soc", "phh2o"]
TERRAIN_BANDS = ["elevation", "slope", "aspect"]
COORD_BANDS = ["longitude", "latitude"]

LEGACY_BANDS = (LEGACY_HARMONIC_BANDS + LEGACY_TREATMENTS + LEGACY_OUTCOMES
                + SOIL_BANDS + TERRAIN_BANDS + COORD_BANDS)
assert len(LEGACY_BANDS) == 61


# ---------------------------------------------------------------------------
# v2 layout
# ---------------------------------------------------------------------------

PRE_HARMONIC_BANDS = [f"pre_{b}" for b in LEGACY_HARMONIC_BANDS]
FP_HARMONIC_BANDS = [f"fp_{b}" for b in LEGACY_HARMONIC_BANDS]

PHENO_BLOCK_BANDS = (
    [f"ndvi_m{_mm(m)}" for m in SEASON_MONTHS]
    + [f"pndvi_m{_mm(m)}" for m in PREV_EARLY_MONTHS]
    + ["ndvi_summer", "vhvv_summer",
       "evi_peak", "n_peak", "n_late", "ndvi_gb",
       "ndvi_fert", "ndre_fert", "n_fert",
       "onset_base", "n_early"]
    + [f"onset_d{int(round(d * 100)):02d}" for d in ONSET_DELTAS]
)

S1_EVENT_BANDS = []
for _w in ("summer", "early"):
    S1_EVENT_BANDS.append(f"s1v_{_w}")
    S1_EVENT_BANDS += [f"s1w{t}_{_w}" for t in WETTING_DB_THRESHOLDS]

CLIMATE_BANDS = [
    "prcp_summer", "prcp_early", "prcp_late",
    "tmean_early", "tmean_late", "tmax_late",
    "gdd_early", "gdd_late",
    "pet_early", "pet_late",
    "cwb_early", "cwb_late",
    "swvl1_sep",
]

LANDCOVER_BANDS = [
    "lc_tree", "lc_shrub", "lc_grass", "lc_crop", "lc_built",
    "lc_bare", "lc_water", "lc_wetland",
    "wc_tempcrops", "wc_wintercereals", "wc_irrigation",
    "jrc_water",
]

LEGACY_COMPAT_BANDS = [f"lg_{b}" for b in LEGACY_TREATMENTS + LEGACY_OUTCOMES]


def v2_band_names():
    """Exact v2 export band order. stack_v2.build_v2_stack selects this order."""
    return (PRE_HARMONIC_BANDS + PHENO_BLOCK_BANDS + S1_EVENT_BANDS
            + CLIMATE_BANDS + LANDCOVER_BANDS + SOIL_BANDS + TERRAIN_BANDS
            + LEGACY_COMPAT_BANDS + FP_HARMONIC_BANDS + COORD_BANDS)


V2_BANDS = v2_band_names()


def layout_for_band_count(n):
    """Return the band-name list for an export with n bands, or None."""
    if n == len(LEGACY_BANDS):
        return list(LEGACY_BANDS)
    if n == len(V2_BANDS):
        return list(V2_BANDS)
    return None


if __name__ == "__main__":
    print(f"legacy bands : {len(LEGACY_BANDS)}")
    print(f"v2 bands     : {len(V2_BANDS)}")
    assert len(set(V2_BANDS)) == len(V2_BANDS), "duplicate band names"
