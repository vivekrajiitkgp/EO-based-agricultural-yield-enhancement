"""
dml/nuisance.py
---------------
First-stage nuisance model fitting for the Double/Debiased ML pipeline.

In DML, causal identification requires two nuisance models per treatment:

    m(X) = E[Y | X]   -- outcome model (predicts yield proxy from confounders)
    e(X) = E[T | X]   -- treatment model (predicts treatment from confounders)

Residuals from both are used in the second stage to estimate the causal
effect theta:

    (Y - m_hat(X)) = theta * (T - e_hat(X)) + noise

This module fits both nuisance models using geographic cross-fitting
(spatial k-fold from folds.py), so residuals are always predicted on
held-out spatial tiles, never on the pixels used for fitting.

Learners supported:
    rf          Random Forest (robust default)
    gbm         Gradient Boosting (higher accuracy, slower)
    elasticnet  Fast linear baseline
    catboost    CatBoost gradient boosting (fast, no hyperparameter tuning needed)
    stacking    Cross-validated stack of RF + GBM + ElasticNet (proposal spec)
    stacking4   Cross-validated stack of RF + GBM + ElasticNet + CatBoost

All 8 nuisance targets (3 outcomes + 5 treatments) are fitted in parallel
using joblib with processes backend for full CPU utilisation.

Per-learner R² is tracked separately within stacking for model comparison
diagnostics, comparing RF, linear models and CatBoost
metrics.
"""

import warnings
import numpy as np
from pathlib import Path
import pandas as pd
from collections import namedtuple
import os
from joblib import Parallel, delayed

# Inner threads per base learner. On an N-thread machine with 8 target
# processes running in parallel, the efficient split is N // 8 threads
# each (bounded at 16 by default). Override with
# AGRI_INNER_THREADS. This fills the whole machine instead of leaving it
# half-idle at the old hard-coded 4.
def _inner_threads():
    env = os.environ.get('AGRI_INNER_THREADS')
    if env:
        try:
            return max(1, int(env))
        except ValueError:
            pass
    n_cpu = os.cpu_count() or 8
    return max(2, min(16, n_cpu // 8))

_INNER = _inner_threads()

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    StackingRegressor,
)
from sklearn.linear_model import ElasticNetCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone, BaseEstimator, RegressorMixin

from .folds import spatial_kfold


# ---------------------------------------------------------------------------
# Named tuple for residuals output
# ---------------------------------------------------------------------------

Residuals = namedtuple("Residuals", ["Y_res", "T_res", "fold_ids",
                                      "learner_r2"])


# ---------------------------------------------------------------------------
# Base learner definitions
# ---------------------------------------------------------------------------

def _make_random_forest():
    return RandomForestRegressor(
        n_estimators=300,
        max_features="sqrt",
        min_samples_leaf=5,
        n_jobs=_INNER,    # inner parallelism per fold; scales to the host
        random_state=42,
    )


def _make_gradient_boosting():
    return GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        random_state=42,
    )


def _make_elasticnet():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model",  ElasticNetCV(
            l1_ratio=[0.1, 0.5, 0.9, 1.0],
            cv=5,
            max_iter=2000,
            n_jobs=2,
            random_state=42,
        )),
    ])


def _make_catboost():
    """
    CatBoost gradient boosting -- fast, robust to hyperparameter choice,
    handles mixed feature types without preprocessing.
    Used for comparisons with RF and linear nuisance models.
    Falls back to GBM if catboost is not installed.
    """
    try:
        from catboost import CatBoostRegressor
        return CatBoostRegressor(
            iterations=300,
            learning_rate=0.05,
            depth=6,
            random_seed=42,
            verbose=0,
            thread_count=_INNER,
        )
    except ImportError:
        import warnings
        warnings.warn(
            "catboost not installed -- falling back to GradientBoostingRegressor. "
            "Install with: pip install catboost",
            UserWarning,
        )
        return _make_gradient_boosting()


def _make_stacking_ensemble(include_catboost=False):
    """
    Stack base learners with ElasticNet as meta-learner.
    include_catboost=True adds CatBoost as a 4th base learner.
    """
    estimators = [
        ("rf",   _make_random_forest()),
        ("gbm",  _make_gradient_boosting()),
        ("enet", _make_elasticnet()),
    ]
    if include_catboost:
        estimators.append(("catboost", _make_catboost()))

    meta = ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9, 1.0], cv=5,
                        max_iter=2000, random_state=42)
    return StackingRegressor(
        estimators=estimators,
        final_estimator=meta,
        cv=5,
        n_jobs=2,
    )


# ---------------------------------------------------------------------------
# Learner registry
# ---------------------------------------------------------------------------

LEARNERS = {
    "rf"        : _make_random_forest,
    "gbm"       : _make_gradient_boosting,
    "elasticnet": _make_elasticnet,
    "catboost"  : _make_catboost,
    "stacking"  : _make_stacking_ensemble,
    "stacking4" : lambda: _make_stacking_ensemble(include_catboost=True),
}


# ---------------------------------------------------------------------------
# Per-learner R2 tracking wrapper
# ---------------------------------------------------------------------------

class LearnerTrackingWrapper(BaseEstimator, RegressorMixin):
    """
    Wraps a StackingRegressor so that each base learner can be scored on
    the held-out spatial fold, on the same rows as the ensemble. Scores are
    pooled over folds exactly like the ensemble R2 in `nuisance_r2`.
    """
    def __init__(self, stacking_model):
        self.stacking_model = stacking_model

    def fit(self, X, y):
        self.stacking_model.fit(X, y)
        return self

    def predict(self, X):
        return self.stacking_model.predict(X)

    def heldout_predictions(self, X):
        return {name: np.asarray(est.predict(X), dtype=float)
                for name, est in self.stacking_model.named_estimators_.items()}


# ---------------------------------------------------------------------------
# Single fold worker
# ---------------------------------------------------------------------------

def _fit_one_fold(fold_args):
    """
    Worker function for parallel fold fitting.

    Guards against a constant training target within this fold. This
    happens when a treatment or outcome proxy has globally low variance
    in the AOI (e.g. fertilisation_proxy or rotation_proxy collapsing
    to a single fallback value across an entire spatial fold in a
    sparse-coverage mountain AOI). CatBoost raises a hard error in this
    case ("All train targets are equal") because a regression loss is
    undefined against a zero-variance target. RandomForest and GBM tend
    to degrade silently (predicting the constant); CatBoost does not.

    When the training target is constant, every base learner is skipped
    and a trivial constant predictor (predicting the training mean) is
    used instead. This keeps residuals well-defined (they become exactly
    zero for this fold, which is the correct behaviour: there is no
    signal to explain because there is no variance to explain it with)
    and lets the pipeline continue to the next fold and target.
    """
    fid, train_idx, test_idx, X_vals, y_vals, model_fn, track = fold_args
    X_train = X_vals[train_idx]
    y_train = y_vals[train_idx]
    X_test  = X_vals[test_idx]
    y_test  = y_vals[test_idx]

    base_r2 = {}

    if np.nanstd(y_train) < 1e-10:
        # Constant (or all-NaN) training target in this fold: skip model
        # fitting entirely and predict the constant value. This is the
        # only mathematically correct behaviour, and avoids the
        # CatBoost "All train targets are equal" crash.
        const_val = float(np.nanmean(y_train)) if len(y_train) else 0.0
        y_pred = np.full_like(y_test, const_val, dtype=float)
    else:
        model = model_fn()
        if track and hasattr(model, "estimators"):
            wrapper = LearnerTrackingWrapper(model)
            wrapper.fit(X_train, y_train)
            y_pred  = wrapper.predict(X_test)
            base_r2 = wrapper.heldout_predictions(X_test)   # name -> preds
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

    residuals = y_test - y_pred
    rmse      = np.sqrt(np.mean(residuals ** 2))
    return fid, test_idx, residuals, rmse, base_r2


def _fit_residuals_one_target(X, target, coords, model_fn,
                               n_rows, n_cols, target_name, verbose,
                               n_jobs=-1, track_base_learners=False):
    """
    Fit nuisance model for one target using parallel geographic cross-fitting.
    Uses processes backend for full CPU utilisation with sklearn models.
    """
    residuals_s = pd.Series(np.nan, index=X.index, name=target_name)
    fold_ids_s  = pd.Series(np.nan, index=X.index, name="fold_id")

    X_vals = X.values
    y_vals = target.values

    fold_args = [
        (fid, train_idx, test_idx, X_vals, y_vals,
         model_fn, track_base_learners)
        for fid, train_idx, test_idx
        in spatial_kfold(X, None, None, coords, n_rows=n_rows, n_cols=n_cols)
    ]

    # Folds are fitted sequentially inside this worker: the caller already
    # parallelises over targets with processes, and a second, nested process
    # pool is unreliable with CatBoost. Each model still uses its own
    # internal threads.
    results = [_fit_one_fold(args) for args in fold_args]

    # Pool held-out base-learner predictions over all folds, so that the
    # per-learner R2 is computed on the same rows and with the same formula
    # as the ensemble R2 in nuisance_r2 (pooled, not a mean of fold R2s).
    base_pred_s = {}
    for fid, test_idx, res, rmse, base_preds in results:
        residuals_s.iloc[test_idx] = res
        fold_ids_s.iloc[test_idx]  = fid
        for name, pred in (base_preds or {}).items():
            if name not in base_pred_s:
                base_pred_s[name] = np.full(len(y_vals), np.nan)
            base_pred_s[name][test_idx] = pred
        if verbose:
            print(f"    [{target_name}] fold {fid:2d} -- "
                  f"n_test={len(test_idx):4d}  RMSE={rmse:.4f}")

    avg_base_r2 = {}
    ss_tot = np.nansum((y_vals - np.nanmean(y_vals)) ** 2)
    for name, pred in base_pred_s.items():
        ok = np.isfinite(pred)
        ss_res = np.nansum((y_vals[ok] - pred[ok]) ** 2)
        avg_base_r2[name] = float(1.0 - ss_res / (ss_tot + 1e-12)) if ok.any() else np.nan

    return residuals_s, fold_ids_s, avg_base_r2


# ---------------------------------------------------------------------------
# Parallel multi-target fitting
# ---------------------------------------------------------------------------

def _fit_target_parallel(args):
    """Top-level worker for fitting one target variable (all folds)."""
    (target_name, X_vals, y_vals, X_index, coords,
     model_fn, n_rows, n_cols, verbose, track) = args

    X_df = pd.DataFrame(X_vals, index=X_index)
    y_s  = pd.Series(y_vals, index=X_index, name=target_name)

    residuals, fold_ids, base_r2 = _fit_residuals_one_target(
        X_df, y_s, coords, model_fn,
        n_rows, n_cols, target_name, verbose,
        n_jobs=_INNER,       # inner fold parallelism per target
        track_base_learners=track,
    )
    return target_name, residuals, fold_ids, base_r2


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def fit_nuisance_models(
    data,
    learner="stacking",
    n_rows=4,
    n_cols=6,
    n_jobs=-1,
    verbose=True,
):
    """
    Fit outcome and treatment nuisance models for all targets using
    geographic cross-fitting. All 8 targets (3 outcomes + 5 treatments)
    are fitted in parallel.

    Parameters
    ----------
    data : ParcelData
    learner : str
        One of: rf, gbm, elasticnet, catboost, stacking, stacking4.
    n_rows, n_cols : int
        Spatial fold grid dimensions.
    n_jobs : int
        Number of parallel target-fitting workers. -1 uses all cores.
    verbose : bool

    Returns
    -------
    Residuals
        Named tuple: Y_res, T_res, fold_ids, learner_r2.
    """
    if learner not in LEARNERS:
        raise ValueError(f"Unknown learner '{learner}'. "
                         f"Choose from: {list(LEARNERS.keys())}")

    model_fn = LEARNERS[learner]
    track    = learner in ("stacking", "stacking4")

    X      = data.X
    T      = data.T
    Y      = data.Y
    coords = data.coords

    all_targets = (
        [(col, "outcome")   for col in Y.columns] +
        [(col, "treatment") for col in T.columns]
    )

    print(f"\n[nuisance] Fitting {len(all_targets)} nuisance models "
          f"({learner}, {n_rows}x{n_cols} folds) ...")

    # Build args for each target
    target_args = []
    for col, kind in all_targets:
        vals = Y[col].values if kind == "outcome" else T[col].values
        target_args.append((
            col, X.values, vals, X.index, coords,
            model_fn, n_rows, n_cols,
            verbose and (len(all_targets) <= 4),   # suppress per-fold on large runs
            track,
        ))

    # One process per target (at most 8); each process fits its folds
    # sequentially, so CatBoost is imported once per clean process.
    n_outer = min(8, len(target_args))
    target_results = Parallel(n_jobs=n_outer, prefer="processes")(
        delayed(_fit_target_parallel)(args) for args in target_args
    )

    Y_res_dict = {}
    T_res_dict = {}
    fold_ids   = None
    learner_r2_dict = {}

    for target_name, residuals, fids, base_r2 in target_results:
        if target_name in Y.columns:
            Y_res_dict[target_name] = residuals
        else:
            T_res_dict[target_name] = residuals
        if fold_ids is None:
            fold_ids = fids
        if base_r2:
            learner_r2_dict[target_name] = base_r2

    Y_res = pd.DataFrame(Y_res_dict)
    T_res = pd.DataFrame(T_res_dict)

    print(f"\n[nuisance] Done.")
    print(f"  Outcome  residuals : {Y_res.shape}  "
          f"  missing: {Y_res.isna().sum().sum()}")
    print(f"  Treatment residuals: {T_res.shape}  "
          f"  missing: {T_res.isna().sum().sum()}")

    return Residuals(Y_res=Y_res, T_res=T_res, fold_ids=fold_ids,
                     learner_r2=learner_r2_dict)


# ---------------------------------------------------------------------------
# R2 diagnostics
# ---------------------------------------------------------------------------

def nuisance_r2(data, residuals, output_dir=None, verbose=True):
    """
    Compute out-of-fold R2 for every outcome and treatment nuisance model.

    For stacking/stacking4 runs, also writes learner_metrics.csv with
    per-base-learner R2 (RF vs GBM vs ElasticNet vs CatBoost).

    R2 < 0 means the model performs worse than predicting the mean —
    a warning sign that confounders are insufficient or the learner
    is underfitting.

    Parameters
    ----------
    data : ParcelData
    residuals : Residuals
    output_dir : str or Path, optional
        If provided, writes:
            {output_dir}/r2_summary.csv       — overall per-variable R2
            {output_dir}/learner_metrics.csv  — per-base-learner R2
                                                (stacking only)
    verbose : bool

    Returns
    -------
    pd.DataFrame
        Overall R2 scores with column 'r2', indexed by variable name.
    """
    scores = {}

    for col in data.Y.columns:
        y     = data.Y[col].values
        res   = residuals.Y_res[col].values
        ss_res = np.nansum(res ** 2)
        ss_tot = np.nansum((y - np.nanmean(y)) ** 2)
        scores[col] = 1.0 - ss_res / (ss_tot + 1e-12)

    for col in data.T.columns:
        t     = data.T[col].values
        res   = residuals.T_res[col].values
        ss_res = np.nansum(res ** 2)
        ss_tot = np.nansum((t - np.nanmean(t)) ** 2)
        scores[col] = 1.0 - ss_res / (ss_tot + 1e-12)

    r2_df = pd.DataFrame.from_dict(scores, orient="index", columns=["r2"])
    r2_df.index.name = "variable"

    if verbose:
        print("\n[nuisance] Out-of-fold R2 summary:")
        print(r2_df.to_string(float_format="{:.4f}".format))

    low_r2 = r2_df[r2_df["r2"] < 0.1]
    if not low_r2.empty:
        print("\n[nuisance] WARNING: low R2 (<0.1) for:")
        for var, row in low_r2.iterrows():
            print(f"  {var:35s}  R2={row['r2']:.4f}")

    # --- Write CSVs if output_dir provided ---
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Overall R2 summary
        r2_path = output_dir / "r2_summary.csv"
        r2_df.to_csv(r2_path)
        if verbose:
            print(f"[nuisance] R2 summary saved: {r2_path}")

        # Per-base-learner metrics (stacking runs only)
        if residuals.learner_r2:
            rows = []
            for variable, learner_scores in residuals.learner_r2.items():
                overall = scores.get(variable, np.nan)
                for learner_name, lr2 in learner_scores.items():
                    rows.append({
                        "variable"    : variable,
                        "learner"     : learner_name,
                        "base_r2"     : round(lr2, 6) if not np.isnan(lr2) else np.nan,
                        "ensemble_r2" : round(overall, 6),
                    })

            learner_df = pd.DataFrame(rows)
            # Pivot for readability: rows=variables, cols=learners
            try:
                pivot = learner_df.pivot(
                    index="variable", columns="learner", values="base_r2"
                )
                pivot["ensemble_r2"] = learner_df.groupby(
                    "variable")["ensemble_r2"].first()
                pivot.index.name = "variable"
                pivot.columns.name = None
                lm_path = output_dir / "learner_metrics.csv"
                pivot.to_csv(lm_path, float_format="%.6f")
            except Exception:
                # Fallback: write long-form
                lm_path = output_dir / "learner_metrics.csv"
                learner_df.to_csv(lm_path, index=False, float_format="%.6f")

            if verbose:
                print(f"[nuisance] Per-learner R2 saved: {lm_path}")
                print("\n[nuisance] Learner comparison (base R2, averaged across folds):")
                try:
                    print(pivot.to_string(float_format="{:.4f}".format))
                except Exception:
                    print(learner_df.to_string())

    return r2_df


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------
