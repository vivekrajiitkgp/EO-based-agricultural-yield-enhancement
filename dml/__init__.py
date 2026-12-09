# dml package: Double/Debiased Machine Learning stage.
# Runs locally in Python after the Earth Engine export (see environment.yml).
#
# Pipeline v2 (run_dml.py):
#   proxies.py -> sample.py -> data.py -> folds.py -> nuisance.py ->
#   inference.py -> estimator.py -> refutation.py / sensitivity.py ->
#   heterogeneity.py -> validation.py -> maps.py
# Pipeline v1 (run_dml_legacy.py):
#   data_legacy.py -> folds.py -> nuisance.py -> estimator_legacy.py ->
#   diagnostics.py -> refutation_legacy.py -> maps.py
#
# Submodules are imported on demand so that the estimation core runs on a
# machine without the geospatial stack (geopandas, rasterio, econml).
