<p align="center">
  <img src="docs/logo.svg" alt="CausalML4Agri" width="120">
</p>

<h1 align="center">CausalML4Agri</h1>

<p align="center">
Causal machine learning on Earth-observation crop proxies<br>
ENFIELD Exchange Scheme · ERATOSTHENES Centre of Excellence · CNR-IRSA
</p>

<p align="center">
  <a href="https://www.youtube.com/@CausalML4Agri"><img src="https://img.shields.io/badge/YouTube-CausalML4Agri-red?logo=youtube&logoColor=white" alt="YouTube"></a>
  <img src="https://img.shields.io/badge/version-2.1.0-informational" alt="Version 2.1.0">
  <img src="https://img.shields.io/badge/python-3.11-blue" alt="Python 3.11">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT licence">
</p>

This repository contains the workflow used to relate satellite-derived
management indicators to crop-growth proxies in Mediterranean agriculture,
applied at 100 m in the Paphos district of Cyprus over the 2020/21 to
2022/23 seasons. It accompanies the article

> V. Raj, S. P. Neophytides, M. Mavrovouniotis, M. Berardi and
> V. Schiano Di Cola, *Double machine learning on Earth observation proxies
> of agricultural management in a Mediterranean landscape*, Environmental
> Research Communications (manuscript ERC-106499, revised version).

The main estimates of the article were produced with release v2.0.2 and its
robustness results with release **v2.1.0**, which leaves the main estimation
unchanged; the submitted version used release v1.1.0.

Treatments and outcomes are remote-sensing proxies, not field records of
management or harvested yield; estimates are associations between satellite
proxies under stated identification assumptions.

## Versions

| | v2.1.0 (default, revised article) | v1.1.0 (submitted manuscript) |
| --- | --- | --- |
| Entry points | `run_pipeline.py --spec v2`, `run_dml.py`, `run_paphos_v2.sh`, `run_robustness.py`, `run_paphos_robustness.sh`, `make_article_figures.py`, `make_article_tables.py` | `run_pipeline.py --spec legacy`, `run_dml_legacy.py` |
| Adjustment set | harmonics of the 12 months **before** each season; weather (CHIRPS, ERA5-Land); land-cover composition (WorldCover, WorldCereal); soil; terrain; season effects; observation counts | harmonics fitted once over 2020 to 2023; soil; terrain |
| Temporal design | treatments measured up to 15 February, outcomes from 15 February; no Sentinel-2 image enters both | overlapping windows |
| Proxies | built in Python from exported building blocks (`dml/proxies.py`), every threshold configurable | built in Earth Engine with fixed constants |
| Sample | cropland fraction >= 0.5, water excluded, documented in `sample_flow.csv`; each run requires only its own outcomes to be observed (`--outcomes`) | optional WorldCereal mask |
| Cross-fitting | square spatial blocks sized from residual variograms (2 km, 110 blocks in the article), K = 5, repeated over ten random partitions | one 4 x 6 leave-one-tile-out partition |
| Inference | block-clustered SEs (t with G - 1 df), cell-clustered and HC SEs alongside, wild cluster bootstrap | HC SEs |
| Diagnostics | future-treatment placebo, block subsampling, omitted-variable robustness values with covariate-group benchmarks, E-value, permutation placebo judged on centring | 5 permutations, random covariate, 5 subsets, E-value |
| Heterogeneity | causal forest without coordinates; BLP calibration test and sorted group effects with clustered SEs; cell-level counts | forest with coordinates |
| Sensitivity | thresholds, sample (cropland fraction, annual crops, tree cover, winter cereals, pure cells), imputation, and the v1 proxies and adjustment set on the same rows; robustness runs on observed-weather records, larger blocks, joint adjustment, a shorter NDVI integral and the future-treatment placebo with the main learner | none |

A v2 export also carries the v1 proxies (`lg_*`) and the v1 harmonics
(`fp_*`), so both specifications can be estimated on the same rows
(`run_proxy_sensitivity.py` does this as part of its decomposition).

## Install

```bash
conda env create -f environment.yml
conda activate agri_causal_ml
python -m unittest discover -s tests       # offline, synthetic data
```

`requirements-paper.txt` lists the exact versions of the estimation
packages used for the article, as recorded in `run_manifest.json`
(Python 3.11.15, scikit-learn 1.9.1, CatBoost 1.2.10, EconML 0.17.1,
NumPy 2.4.6, pandas 3.1.2, SciPy 1.15.3, joblib 1.6.0).

## Reproducing the revised article (v2.1.0)

### 1. Earth Engine export and cell-level table

```bash
export AGRI_GCS_BUCKET=<your-bucket>
python run_pipeline.py --no-prompt --spec v2 --no-asset \
  --aoi paphos --resolution 100 --project <your-ee-project>
# downloads automatically when the export tasks finish, then:
python prepare_dml_input.py --input downloads/agri_causal_paphos/100m \
  --output dml_inputs/paphos_100m_v2_all_seasons.csv --merge --version 2
```

Earth Engine access is required for this step only. The derived cell-level
table used in the article is archived with the release (see the data
availability statement of the article), so the estimation can be
reproduced without Earth Engine; its SHA-256 checksum is recorded in every
`run_manifest.json`.

### 2. Estimation, diagnostics and sensitivity

```bash
nohup ./run_paphos_v2.sh > logs/paphos_v2_all.log 2>&1 &
tail -f logs/paphos_v2_all.log
```

The script runs the four estimations of the article unattended:

| Run | Output directory | Content |
| --- | --- | --- |
| A | `dml_outputs_paphos_100m_v2` | peak EVI and NDVI integral (19,685 cell-seasons, 6,615 cells) |
| B | `dml_outputs_paphos_100m_v2_greenup` | green-up rate (15,893 cell-seasons, 6,609 cells) |
| C | `dml_outputs_paphos_100m_v2/sensitivity` | sensitivity variants for run A |
| D | `dml_outputs_paphos_100m_v2_greenup/sensitivity` | sensitivity variants for run B |

Green-up rate needs a clear image between 15 February and 15 March, which
most cells lack in winter 2021/22; it is therefore estimated separately so
that it does not remove rows from the other two outcomes. A run whose
results file already exists is skipped, so the script can be restarted
after an interruption. Settings can be changed through environment
variables (`IN`, `OUT`, `REPS`, `BLOCK_KM`, `LEARNER`,
`AGRI_INNER_THREADS`). `make quick` gives a fast check (histogram
gradient boosting, two partitions) before the full run.

Individual sensitivity variants can be run with
`run_proxy_sensitivity.py --only <name>`, for example
`--only "tree cover" "winter cereals" "pure"` for the sample restrictions
that address perennial crops and mixed cells.

### 3. Robustness runs

```bash
nohup ./run_paphos_robustness.sh > logs/paphos_robustness.log 2>&1 &
tail -f logs/paphos_robustness.log
```

These use the same cell-level table, so no Earth Engine export is needed.
The script first runs everything with histogram gradient boosting (output
directory `..._robustness_quick`, a first look) and then with the stacking
ensemble (`..._robustness`, the article). Finished stages are skipped on
restart. `ROBUSTNESS.md` in the output directory collects the tables, and two
archives (`..._results.zip`, `..._data.zip`) are written next to it.

| Question | Stage | File |
| --- | --- | --- |
| Do the results hold where the weather covariates are observed? | `no_imputed`, `no_imputed_any`, `post` | `scenarios/no_imputed_*.csv`, `group_contrasts.csv` |
| Which covariates drive the forest splits, and does the surface depend on imputed variables? | `forest` | `forest/importance_*.csv`, `forest/surface_*.csv`, `forest/calibration.csv` |
| Does June matter for the NDVI integral? | outcome `ndvi_integral_may` in every stage | `scenarios/*_A.csv`, `lead_placebo_A.csv` |
| Do results depend on block side, grid origin or assumed dependence length? | `block3`, `block4`, `block5`, `origins`, `post` | `scenarios/block*_*.csv`, `block_origins.csv`, `cluster_length.csv`, `residual_ranges_main_learner.csv` |
| Is an association carried by another practice proxy? | `controls`, `post` | `scenarios/controls_A.csv`, `joint_regression.csv` |
| Does the placebo verdict depend on the learner or the partition? | `lead` | `lead_placebo_A.csv`, `lead_placebo_B.csv` |
| Does any covariate observed in the outcome period matter? | `outcome_period`, `worldcover` | `scenarios/outcome_period_A.csv`, `scenarios/worldcover_A.csv` |
| All restrictions at once? | `combined` | `scenarios/combined_A.csv` |
| Do persistent cell characteristics carry the association? | `post` | `within_cell.csv` |
| What does the irrigation proxy measure, and where does the variation behind the estimate lie? | `proxy`, `variation` | `irrigation_proxy_*.csv` |

The figures (forest plot and maps) and the tables of these runs are written with

```bash
python make_article_figures.py --main dml_outputs_paphos_100m_v2 \
  --greenup dml_outputs_paphos_100m_v2_greenup \
  --robustness dml_outputs_paphos_100m_v2_robustness \
  --output-dir figures_article
python make_article_tables.py --robustness dml_outputs_paphos_100m_v2_robustness \
  --output-dir tables_article
```

`make_article_tables.py` writes table 6 and supplementary tables S11 to S14.

### 4. Where the results of the article come from

| Article | File (run A, and run B for green-up rate) |
| --- | --- |
| Table 1, table S2 | `proxy_windows.csv` |
| Table 2 | `nuisance_r2.csv` |
| Table 3, figure 3, table S1 | `ate_results.csv` |
| Figure 3 (placebo), table 4, table S4 | `robustness_lead_placebo.csv`, `robustness_split_stability.csv`, `robustness_block_subsampling.csv`, `robustness_permutation.csv`, `robustness_criteria.csv` |
| Table 5, table S6 | `sensitivity/proxy_sensitivity.csv` |
| Table S3 | `sample_flow.csv`, `missingness.csv`, `imputation.csv` |
| Table S5 | `sensitivity_robustness_values.csv`, `sensitivity_benchmarks.csv` |
| Table S7 | `learner_settings.json` |
| Table S8 | `proxy_validation.csv`, `treatment_correlations.csv` |
| Table S9 | `heterogeneity_tests.csv`, `gates.csv`, `cate_summary.csv` |
| Figure S1 | `variogram_ranges.csv`, `variograms.png` |
| Figures 2, S2 | `maps/raw_*.tif` (proxy rasters) |
| Figures 4, S3 | `maps/cate_*.tif`, `cells/cate_cells_*.csv` (conditional surfaces per cell) |

Main outputs of `run_dml.py`:

| File | Content |
| --- | --- |
| `sample_flow.csv`, `missingness.csv`, `imputation.csv` | how the sample was formed; missing covariates by season before imputation; how each was filled |
| `proxy_windows.csv`, `proxy_validation.csv`, `treatment_correlations.csv` | data and window of every proxy; checks against WorldCereal irrigation, radar against optical cover; onset distribution |
| `variogram_ranges.csv`, `variograms.png` | residual autocorrelation ranges and the chosen block size |
| `nuisance_r2.csv` | out-of-fold R2 per target (median, min, max over partitions) and per base learner |
| `ate_results.csv` | theta with block-clustered CI, cell-clustered and HC SEs, wild-bootstrap p, effects per SD, IQR and residual SD of the treatment, standardised effects, residual-variation share, E-value |
| `robustness_*.csv`, `robustness_summary.csv`, `robustness_criteria.csv` | diagnostics and the criterion each is read against |
| `sensitivity_robustness_values.csv`, `sensitivity_benchmarks.csv` | omitted-variable robustness values and bounds for confounders as strong as each covariate group |
| `cate_summary.csv`, `heterogeneity_tests.csv`, `gates.csv`, `cells/` | forest surfaces: record and unique-cell counts, sign classes, calibration tests |
| `learner_settings.json`, `run_manifest.json`, `RESULTS.md` | all hyperparameters; input checksum, code revision, package versions; summary |

## Reproducing the submitted estimates (v1)

```bash
export AGRI_AOI_RELATIVE_PROXIES=0
python run_pipeline.py --no-prompt --spec legacy --no-asset --no-cereal-mask \
  --aoi paphos --resolution 100 --project <your-ee-project>
python prepare_dml_input.py --input downloads/agri_causal_paphos/100m \
  --output dml_inputs/paphos_100m_all_seasons.csv --merge --version 1
make legacy
```

## Proxy definitions (v2)

| Proxy | Definition | Data, window |
| --- | --- | --- |
| Irrigation | median NDVI of the dry season before sowing; rainfed cropland is bare or senescent in the Cypriot summer, so green cropland is likely to have a water supply. Variant (`--irr-mode radar`): share of rain-free consecutive Sentinel-1 acquisition pairs (same relative orbit, CHIRPS < 2 mm in between) with a VV increase of at least 3 dB | S2; 1 Jul to 1 Oct (radar variant: S1 and CHIRPS, 1 Jul to 15 Feb) |
| Sowing (green-up onset) | days from 1 Oct to the first acquisition with NDVI at least 0.10 above the autumn baseline (5th percentile) | S2; 1 Sep to 15 Feb |
| Cover crop | soil cover in the dry season from radar volume scattering, VH minus VV at least -7 dB (residue, stubble or vegetation). Variant (`--cover-mode optical`): summer NDVI at least 0.25 | S1 (S2); 1 Jul to 1 Oct |
| Fertilisation | canopy chlorophyll content index: NDRE scaled between the sample's 5th and 95th percentile NDRE envelopes at the same NDVI; same-window NDVI added to the adjustment set | S2 B8A, B5, B8, B4; 1 Jan to 15 Feb |
| Rotation | RMS difference of the October to January monthly NDVI profiles of this and the previous season | S2 |
| Peak EVI | maximum EVI | S2; 1 Mar to 1 Jun |
| NDVI integral | trapezoidal integral of monthly NDVI medians (linear between months, constant to the edges), NDVI x days | S2; 1 Mar to 1 Jul |
| Green-up rate | (maximum monthly NDVI, March to May, minus NDVI of 15 Feb to 15 Mar) per 30 days, floored at zero | S2; 15 Feb to 1 Jun |

Thresholds are command-line options of `run_dml.py` and are varied in
`run_proxy_sensitivity.py`. Window boundaries are set in `bands.py`
(`CALENDAR`) for other crop calendars. Never commit service-account keys;
`.gitignore` excludes them.

## Team

Developed at CNR-IRSA within the ENFIELD IDS.2 project led by Vincenzo Schiano Di Cola.

- **Vivek Raj** (GeoIntelligence Exploration UG, Celle, Germany; CNR-IRSA): pipeline design and implementation, vivek.raj@geointelligence-exploration.com
- **Vincenzo Schiano Di Cola** (CNR-IRSA): project lead and maintainer, vincenzoschianodicola@cnr.it
- **Marco Berardi** (CNR-IRSA): scientific supervision

Host supervision: Stelios P. Neophytides and Michalis Mavrovouniotis
(ERATOSTHENES Centre of Excellence). See [AUTHORS.md](AUTHORS.md).

Project channel: [youtube.com/@CausalML4Agri](https://www.youtube.com/@CausalML4Agri)

## Citation and licence

Please cite the article above and the software release; see
[CITATION.cff](CITATION.cff). Released under the MIT licence
([LICENSE](LICENSE)). Changes between releases are listed in
[CHANGELOG.md](CHANGELOG.md), and [docs/REVISION_NOTES.md](docs/REVISION_NOTES.md)
maps each referee comment on the submitted manuscript to the code that
addresses it.

## Funding

<p align="center">
  <img src="docs/eu_funded.png" alt="Funded by the European Union" height="64">
  &nbsp;&nbsp;&nbsp;
  <img src="docs/enfield_logo.png" alt="ENFIELD" height="64">
</p>

The action "Causal Machine Learning for Agricultural Yield Improvement Using Earth
Observation" (IDS.2) has received funding from the European Union, via the
oc4-2025-TES-02 call issued and implemented by the ENFIELD project, under the grant
agreement No 101120657. It reflects only the authors' view; the ENFIELD Project
Coordinator, the Contractor and the European Commission are not responsible for any
use that may be made of the information it contains.
