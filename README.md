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
  <img src="https://img.shields.io/badge/python-3.11-blue" alt="Python 3.11">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT licence">
</p>

This repository contains the workflow used to estimate how satellite-derived
management indicators relate to crop-growth proxies in Mediterranean rainfed
cereal, applied at 100 m in the Paphos district of Cyprus over the 2020/21 to
2022/23 seasons.

It has two stages:

1. **Features (Google Earth Engine).** Sentinel-2 and Sentinel-1 time series are
   reduced to harmonic phenology and combined with SoilGrids soil properties and
   SRTM terrain on a regular grid. Treatment and outcome proxies are computed per
   season.
2. **Estimation (Python).** Partially linear Double Machine Learning (EconML) with
   spatially blocked cross-fitting, a causal forest for spatial heterogeneity, and
   refutation checks: placebo permutation, random common cause, subset stability
   and E-value.

Treatments and outcomes are remote-sensing proxies, not field records of
management or harvested yield; estimates are associations under the stated
identification assumptions.

## Install

```bash
conda env create -f environment.yml
conda activate agri_causal_ml
python -m unittest discover -s tests
```

## Run the estimation on a prepared input

The input is a CSV with one row per 100 m location and season (Earth Engine
export, then `prepare_dml_input.py`). Input data are not distributed here.

```bash
python run_dml.py \
  --input dml_inputs/paphos_100m_all_seasons.csv \
  --output-dir dml_outputs_paphos_100m \
  --learner stacking4 --second-stage insample \
  --grid-rows 4 --grid-cols 6 --scale-m 100 \
  --n-placebo 50 --n-subsets 20 --refute-learner rf \
  --country cyprus
```

`make full`, `make estimate` and `make sensitivity` wrap the same command
(`sensitivity` repeats the estimate with `--second-stage identity`).

Outputs: `ate_results.csv`, `r2_summary.csv`, `learner_metrics.csv`,
`refutation_*.csv`, `diagnostics_circularity.csv`, maps and GeoTIFFs in `maps/`,
and `run_manifest.json` (settings, input hash, code revision, package versions).

## Build the input with Earth Engine

```bash
export AGRI_AOI_RELATIVE_PROXIES=0        # fixed-scale proxies, as used for Paphos
export AGRI_GCS_BUCKET=<your-bucket>
python run_pipeline.py --no-prompt --no-asset --no-cereal-mask \
  --aoi paphos --resolution 100 --project <your-ee-project>
# when the export tasks have finished:
python download_exports.py --aoi paphos --resolution 100 --bucket "$AGRI_GCS_BUCKET"
python prepare_dml_input.py --input downloads/agri_causal_paphos/100m \
  --output dml_inputs/paphos_100m_all_seasons.csv --merge
```

`--no-cereal-mask` disables the optional ESA WorldCereal winter-cereal mask.
Verify the original input's mask, AOI, and season settings before claiming exact
numerical reproduction of previously reported results. Never commit service-account
keys; `.gitignore` excludes them.

## Method notes

| Item | Definition in the code |
| --- | --- |
| Optical / SAR | `COPERNICUS/S2_SR_HARMONIZED`; Sentinel-1 VV, VH, VV−VH |
| Confounders | 42 harmonic coefficients (7 series × 6), 6 SoilGrids properties (0–30 cm), SRTM elevation, slope, aspect |
| Harmonics | fitted once over 2020-01-01 to 2023-12-31; the same coefficients serve all seasons |
| Cropland mask | optional ESA WorldCereal 2021 winter cereals; the example export command disables it |
| Fertilisation proxy | 0.5 × NDVI harmonic trend + 0.5 × peak-season NDVI (Feb–May) |
| Irrigation proxy | June–September NDVI relative to the season mean, with Sentinel-1 VH (summer preceding the season) |
| Sowing proxy | timing of the annual NDVI harmonic, as day of year |
| Outcomes | peak EVI, NDVI seasonal integral, green-up rate |
| Folds | regular 4 × 6 tile grid |
| Nuisance learners | stacking of random forest, gradient boosting, CatBoost, elastic net |
| E-value | d = \|ATE\| · SD(T) / SD(Y), RR = exp(0.91 d) |

The fertilisation proxy and the greenness outcomes share red and near-infrared
reflectance; `diagnostics_circularity.csv` reports the correlation per area.
The sowing proxy, the green-up outcome and half of the fertilisation proxy are
built from harmonic coefficients that are also confounders. ERA5-Land and CHIRPS
are ingested but not part of the exported stack or the adjustment set.

This implementation follows the journal-analysis configuration (NDVI
fertilisation proxy, three seasons, in-sample second stage). Matching published
estimates requires the original input and run settings. The RSCy2026 proceedings
paper used a separate implementation (NDRE proxy, prior-season harmonics,
WorldCereal mask), which is not part of this repository.

## Team

Developed at CNR-IRSA within the ENFIELD IDS.2 project led by Vincenzo Schiano Di Cola.

- **Vivek Raj**: pipeline design and implementation
- **Vincenzo Schiano Di Cola**: project lead and maintainer, vincenzoschianodicola@cnr.it
- **Marco Berardi**: scientific supervision

Host supervision: Stelios P. Neophytides and Michalis Mavrovouniotis
(ERATOSTHENES Centre of Excellence). See [AUTHORS.md](AUTHORS.md).

Project channel: [youtube.com/@CausalML4Agri](https://www.youtube.com/@CausalML4Agri)

## Citation and licence

See [CITATION.cff](CITATION.cff). Released under the MIT licence ([LICENSE](LICENSE)).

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

