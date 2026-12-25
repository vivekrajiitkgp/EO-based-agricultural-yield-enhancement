# Referee points and where they are handled in the code (ERC-106499)

| Point | Concern | Change | Where |
| --- | --- | --- | --- |
| R1.1, R2.1 | fertilisation proxy contains peak NDVI, outcomes are greenness | CCCI (red-edge NDRE given NDVI) on 1 Jan to 15 Feb; NDVI of that window in the adjustment set; outcomes only from 15 Feb; no shared Sentinel-2 image; future-treatment placebo | `dml/proxies.py` (`ccci`, `TREATMENT_EXTRA_X`), `bands.CALENDAR`, `refutation.lead_placebo` |
| R2.1 | one-unit effects outside the observed range | effects per SD, IQR and residual SD of the treatment, standardised by SD of the outcome | `inference.effect_scales`, `ate_results.csv` |
| R1.2 | sowing proxy and green-up rate are functions of X | within-season onset from observations; within-season spring green-up, estimated in a separate run so that its missing base does not remove rows from the other outcomes; X harmonics from the previous 12 months; residual-variation share reported | `stack_v2.onset_blocks`, `proxies.greenup_rate`, `run_dml.py --outcomes`, `run_paphos_v2.sh`, `resid_share_T` |
| R2.2 | irrigation proxy divides by seasonal NDVI | median dry-season NDVI (1 July to 1 October, before the season), no ratio and no in-season data; radar wetting-event frequency with a rain screen as a variant; validation of every candidate against WorldCereal active irrigation; sample variants for perennial crops and mixed cells (annual crops, tree cover, winter cereals, pure cells) | `proxies.irrigation_proxy`, `ingest/s1_events.py`, `proxies.irrigation_frequency`, `validation.proxy_validation`, `dml/sample.py`, `run_proxy_sensitivity.py` |
| R2.3 | cover crop defined through irrigation proxy | soil cover from Sentinel-1, VH minus VV at least -7 dB, independent of the optical irrigation proxy; optical and irrigation-screened variants; radar against optical agreement | `proxies.cover_crop`, `validation.proxy_validation`, `run_proxy_sensitivity.py` |
| R2.4 | rotation uses future seasons | this season vs previous season, Oct to Jan profiles | `proxies.rotation_rms` |
| R2.5, R3.2 | full-period harmonics leak future information | harmonics fitted on 1 July of year Y-1 to 1 July of year Y | `stack_v2.pre_season_harmonics` |
| R1.3, R2.5, R2.6, R3.4 | no weather, no crop type | CHIRPS, ERA5-Land temperature, GDD, Hargreaves ET0, water balance, soil moisture; WorldCover and WorldCereal fractions; season effects | `ingest/climate.py`, `ingest/landcover.py`, `dml/data.py` |
| R2.6 | missingness, imputation, WorldCereal mask, reproducible sample | sample flow, missingness by season, spatial kNN imputation log; explicit cropland restriction | `dml/sample.py` |
| R2.7, R3.3, R3.5 | single partition, dependence, tile size | variogram-based blocks, repeated random partitions, block- and cell-clustered SEs, wild cluster bootstrap | `dml/folds.py`, `dml/inference.py`, `dml/estimator.py` |
| R2.9 | coordinates in the forest; relation to DML | no coordinates by default; forest mean next to DML theta; BLP calibration and GATES with clustered SEs | `dml/heterogeneity.py` |
| R2.10, R3.5 | five repetitions; random covariate is not an OVB test; criteria | future-treatment placebo, 20 block subsamples, OVB robustness values and benchmarks, 1000-draw permutation placebo judged on centring (cell permutation ignores spatial dependence, so its p-value is not used), criteria table; random covariate removed | `dml/refutation.py`, `dml/sensitivity.py` |
| R2.11 | repeated cells; sign classes | records and unique cells, cell-level classes, wording | `heterogeneity.cell_summary`, `dml/maps.py` |
| R2.13 | thresholds, NDVI integral, learner settings, data | sensitivity runner for thresholds, sample and specification; trapezoidal integral; `learner_settings.json`; `run_manifest.json` with input checksum and package versions; archived tables | `run_proxy_sensitivity.py`, `proxies.ndvi_integral`, `run_dml.py` |
| R1.4, R3.1 | no field data; proxy validity | WorldCereal irrigation check; optical vs radar cover; onset distribution; manuscript framing | `dml/validation.py` |
| R2.8, R2.12 | requested citations | not related to the study design (see response letter) | none |

# Second revision (release 2.1.0)

| Point | Request | Change | Where |
| --- | --- | --- | --- |
| R1 major 1, R3.5 | irrigation association on non-imputed records; forest split drivers | records with observed ERA5-Land variables only; contrast with imputed records; forest on those records and without ERA5-Land variables; split importances | `load_parcel_data(exclude_imputed=...)`, `robustness.group_contrast`, `robustness.forest_importance`, stages `no_imputed`, `post`, `forest` |
| R1 major 2 | NDVI integral closed on 31 May; winter cereals | outcome `ndvi_integral_may`; contrast of winter-cereal cells with a clustered test | `proxies.ndvi_integral`, stages `main`, `cereals`, `post` |
| R1 major 3, R3.5 | larger blocks; other practices held fixed | 3, 4 and 5 km blocks, four grid origins, longer dependence lengths; other proxies in the adjustment set and in one regression | `folds.make_blocks(origin=...)`, `robustness.cluster_size_table`, `robustness.joint_plr`, stages `block3` to `block5`, `origins`, `controls` |
| R1 major 4, R3.3 | placebo with the main learner and ten partitions, one criterion for all pairs | placebo for all 15 pairs with the stacking ensemble over ten partitions | `refutation.lead_placebo(reps=...)`, stage `lead` |
| R1 minor 3 | geographic labels | contours and place names | `make_article_figures.py` |
| R3.1 | covariates and the outcome period | test of the calendar; run without any covariate observed in the outcome period | `tests/test_robustness.py`, `data.OUTCOME_PERIOD_X`, stages `outcome_period`, `worldcover` |
| R3.2 | what the irrigation proxy captures | agreement with WorldCereal before and after adjustment, by season and land cover; persistence; radar comparison; magnitude and between-season SD of the adjusted proxy | `robustness.irrigation_character`, `robustness.proxy_variation`, stages `proxy`, `variation` |
