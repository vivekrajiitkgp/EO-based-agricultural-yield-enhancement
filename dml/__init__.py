# dml package — Double/Debiased Machine Learning causal inference stage
# Runs locally in Python after GEE export. Requires the agri_causal_ml
# conda environment (see environment.yml).
#
# Execution order:
#   data.py → folds.py → nuisance.py → estimator.py →
#   diagnostics.py → refutation.py → maps.py

from .data  import load_parcel_data, load_all_seasons
from .folds import assign_folds, spatial_kfold, print_fold_summary
