# Changelog

## 2.1.0

Robustness release for the second revision of the article (ERC-106499). The
main estimation is unchanged: `run_paphos_v2.sh` gives the results of 2.0.2.

* `run_robustness.py`, `run_paphos_robustness.sh` and `dml/robustness.py`:
  records with observed weather only; 3, 4 and 5 km blocks and shifted grid
  origins; irrigation with the other four proxies controlled, and all proxies
  in one regression; no covariate from the outcome period; WorldCover-only
  cropland; all restrictions combined; group contrasts with a clustered test;
  within-cell slopes; standard errors on longer dependence lengths and Conley
  errors; residual and score ranges with the main learner; agreement of the
  irrigation proxy and of its adjusted residual with WorldCereal by season and
  land cover; forest split drivers and forests without imputed weather.
* Outcome `ndvi_integral_may`: NDVI integral closed on 31 May, defined on the
  same records as the March to June integral (request with `--outcomes`).
* `load_parcel_data`: `exclude_imputed`, `drop_x`, `control_other_treatments`,
  `sample_query`, `crop_source="worldcover"`; the returned object flags records
  with imputed covariates.
* `make_blocks` and `build_design`: `origin` shifts the block grid.
* Future-treatment placebo over several partitions with any learner
  (`lead_placebo(reps=...)`, `run_dml.py --lead-learner --lead-reps`).
* Stage `variation`: agreement of the adjusted irrigation proxy, of its
  magnitude and of its between-season SD with WorldCereal (block bootstrap),
  and the estimate without the largest residuals.
* `make_article_figures.py`: forest plot and map figures with contours and
  place labels. `make_article_tables.py`: table 6 and tables S11 to S14.
* Sensitivity variant "imputation: season median" renamed to what it does,
  whole-sample median.

## 2.0.2

Release used for the revised article (ERC-106499).

* Sample variants for perennial-crop confounding of the irrigation proxy:
  annual crops only (WorldCereal temporary crops >= 0.5), WorldCover tree
  cover < 0.1, and both (`load_parcel_data(crop_source=..., max_tree=...)`,
  `run_proxy_sensitivity.py --only`).
* Sample variants for crop type and mixed cells: winter cereals only
  (WorldCereal winter cereals >= 0.5), pure annual-crop cells (temporary
  crops >= 0.9, tree cover < 0.05) and pure winter-cereal cells (winter
  cereals >= 0.9, tree cover < 0.05) (`crop_source="wintercereals"`).
* Documentation: README section on reproducing the revised article, with a
  map from each table and figure to its output file; `requirements-paper.txt`
  with the package versions recorded for the article runs; referee notes
  updated to the final specification.

* `run_dml.py --outcomes` and `run_proxy_sensitivity.py --outcomes`: estimate a
  subset of outcomes; the sample then requires only those outcomes to be
  observed (`load_parcel_data(outcomes=...)`). greenup_rate needs a clear
  image between 15 February and 15 March, which most cells lack in season
  2021, so it is now estimated separately and no longer removes rows from the
  peak EVI and NDVI integral pairs.
* Permutation placebo: the criterion is now centring (|placebo mean| below
  0.1 placebo SD, `placebo_centre_ratio`). Cells are permuted independently,
  so p_perm ignores spatial dependence and is reported but not used as
  evidence.
* `run_paphos_v2.sh`: the four estimation runs of the paper (two main runs,
  two sensitivity runs), unattended and restartable.

## 2.0.1

* Sentinel-2 whole-image cloud filter 0.6 for v2 exports (legacy keeps 0.1).
* Irrigation proxy from dry-season (July to September) NDVI; the Sentinel-1
  wetting-event share is kept as a variant (`--irr-mode radar`).
* Cover crop proxy from radar soil cover (VH minus VV at least -7 dB).
* Proxy validation reports every irrigation candidate against WorldCereal.

## 2.0.0 (revision of ERC-106499)

Earth Engine (pipeline v2, `run_pipeline.py --spec v2`, default)

* New export layout of building blocks (`bands.py`, `stack_v2.py`): window
  composites, observation counts, Sentinel-1 wetting-event tallies, weather,
  land-cover fractions, plus the v1 proxies (`lg_*`) and v1 harmonics
  (`fp_*`) for like-for-like comparison. Masked values are written as -9999.
* Season-specific adjustment-set harmonics fitted on the 12 months before
  each season (`harmonics.fit_harmonics_window`, explicit time origin).
* Crop calendar with a strict separation: treatments up to 15 February,
  outcomes from 15 February (`bands.CALENDAR`).
* NDRE band (B8A, B5) for the canopy chlorophyll content index.
* Sentinel-1 wetting events between consecutive same-orbit acquisitions with
  a CHIRPS rain screen (`ingest/s1_events.py`).
* Weather covariates from CHIRPS and ERA5-Land daily aggregates, Hargreaves
  reference ET with FAO-56 radiation (`ingest/climate.py`).
* Per-cell fractions of ESA WorldCover 2020 classes, WorldCereal 2021
  temporary crops, winter cereals and active irrigation, JRC water
  (`ingest/landcover.py`).
* Export CRS from the UTM zone of the AOI; file names end in `_v2`; band list
  written as a sidecar; failed export tasks stop the run.
* Fixes: Sentinel-2 coverage filter measured over the image footprint (large
  AOIs no longer lose every image); null handling of the AOI-relative stretch
  (`IsEqual().Not()` crash).

Estimation (`run_dml.py`)

* Proxies assembled in Python with configurable thresholds (`dml/proxies.py`).
* Documented sample construction, missingness report and season-wise spatial
  kNN imputation with group missingness indicators (`dml/sample.py`).
* Square spatial blocks, block size from residual semivariograms, random
  block-to-fold assignment repeated over partitions, optional buffer
  (`dml/folds.py`).
* Repeated cross-fitting engine with streamed progress and memory-aware
  process count (`dml/nuisance.crossfit`); `stacking4h` learner (RF,
  histogram gradient boosting, elastic net, CatBoost).
* Partially linear final stage with HC, cell-clustered and block-clustered
  standard errors, median aggregation over partitions, wild cluster
  bootstrap, effects per SD, IQR and residual SD (`dml/inference.py`,
  `dml/estimator.py`).
* Diagnostics with stated criteria: permutation placebo (1000 draws),
  future-treatment placebo, spatial block subsampling, omitted-variable
  robustness values and covariate-group benchmarks, E-value
  (`dml/refutation.py`, `dml/sensitivity.py`).
* Causal forest without coordinates, BLP calibration test and GATES with
  clustered SEs, unique-cell counts (`dml/heterogeneity.py`).
* Proxy checks against WorldCereal irrigation and between optical and radar
  cover definitions (`dml/validation.py`).
* `run_proxy_sensitivity.py`: one-at-a-time threshold, sample and
  specification variants, including v1 proxies and v1 adjustment set on the
  same rows.
* Run record: `learner_settings.json`, `run_manifest.json`, `RESULTS.md`.

Kept for reproduction of the submitted estimates: `run_dml_legacy.py`,
`dml/data_legacy.py`, `dml/estimator_legacy.py`, `dml/refutation_legacy.py`,
`stack.py`, `treatment.py`, `outcome.py`.

## 1.1.0

Version cited in the submitted manuscript.
