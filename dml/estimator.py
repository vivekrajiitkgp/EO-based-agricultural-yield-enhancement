"""
dml/estimator.py
----------------
Average associations of pipeline v2: partially linear DML with repeated
spatially blocked cross-fitting and cluster-robust inference.

Design
    * square spatial blocks of side block_km (chosen from the residual
      variograms, see run_dml.py), assigned at random to K folds; all
      seasons of a cell share its block and therefore its fold
    * R independent random partitions ("repeated cross-fitting")
    * optional buffer: training cells in blocks adjacent to a test block are
      dropped
    * the v1 design (one 4 x 6 leave-one-tile-out partition) is available as
      folds="tiles"

Estimate per treatment-outcome pair
    theta_r from the residuals of partition r (inference.plr_inference),
    then median aggregation over r with the split-adjusted standard error.
    Inference uses block-clustered standard errors with t(G - 1) intervals;
    HC and cell-clustered standard errors are reported next to them, and a
    wild cluster bootstrap p-value is added.

The v1 estimator (EconML LinearDML with an in-sample second stage) is kept
in dml/estimator_legacy.py.
"""

from collections import namedtuple

import numpy as np
import pandas as pd

from dml.data import base_x_columns, x_columns_for
from dml.folds import (make_blocks, block_fold_assignments, splits_from_folds,
                       tile_splits)
from dml.inference import (plr_inference, aggregate_repeats, t_interval,
                           wild_cluster_bootstrap_p, effect_scales)
from dml.nuisance import crossfit
from dml.sensitivity import evalue_row

Design = namedtuple("Design", ["split_sets", "fold_sets", "block_id", "bi", "bj",
                               "block_km", "k", "folds", "buffer_blocks"])


def build_design(data, block_km=2.0, k=5, n_reps=5, seed=0, buffer_blocks=0,
                 folds="blocks", grid_rows=4, grid_cols=6, origin=(0.0, 0.0)):
    lon = data.coords["longitude"].values
    lat = data.coords["latitude"].values
    block_id, bi, bj = make_blocks(lon, lat, block_km, origin=origin)
    if folds == "tiles":
        sp = tile_splits(data.coords, grid_rows, grid_cols)
        fold = np.empty(len(lon), int)
        for f, (_, te) in enumerate(sp):
            fold[te] = f
        return Design([sp], [fold], block_id, bi, bj, block_km, len(sp), "tiles", 0)
    fold_sets = block_fold_assignments(block_id, k=k, n_reps=n_reps, seed=seed)
    split_sets = [splits_from_folds(f, bi, bj, buffer_blocks) for f in fold_sets]
    return Design(split_sets, fold_sets, block_id, bi, bj, block_km, k,
                  "blocks", buffer_blocks)


def subset_design(design, rows):
    """Restrict a design to a subset of rows (positions), keeping folds."""
    rows = np.asarray(rows)
    fold_sets = [f[rows] for f in design.fold_sets]
    bi, bj = design.bi[rows], design.bj[rows]
    split_sets = [splits_from_folds(f, bi, bj, design.buffer_blocks) for f in fold_sets]
    return design._replace(split_sets=split_sets, fold_sets=fold_sets,
                           block_id=design.block_id[rows], bi=bi, bj=bj)


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------

def set_for(data, treatment):
    return treatment if treatment in (data.extra_x or {}) else "base"


def main_targets(data, drop_cols=(), add_cols=None, rows=None, treatments=None,
                 outcomes=None):
    """
    X matrices and targets of the main estimate. drop_cols removes columns
    from every adjustment set (benchmarks); add_cols {treatment: DataFrame}
    appends columns for one treatment's set (lead placebo); rows restricts
    to a subset of positions.
    """
    treatments = treatments or list(data.T.columns)
    outcomes = outcomes or list(data.Y.columns)
    rows = np.arange(len(data.X)) if rows is None else np.asarray(rows)
    drop = set(drop_cols)
    X_sets, targets = {}, []
    need_sets = {set_for(data, t) for t in treatments}
    if add_cols:
        need_sets = {t if t in add_cols else set_for(data, t) for t in treatments}
    for s in sorted(need_sets):
        if s == "base":
            cols = [c for c in base_x_columns(data) if c not in drop]
            X = data.X[cols].values[rows]
        else:
            cols = [c for c in x_columns_for(data, s) if c not in drop]
            X = data.X[cols].values[rows]
            if add_cols and s in add_cols:
                X = np.column_stack([X, np.asarray(add_cols[s])[rows]])
        X_sets[s] = np.ascontiguousarray(X, dtype=float)
        for o in outcomes:
            targets.append(((s, o), s, data.Y[o].values[rows]))
    for t in treatments:
        s = t if (add_cols and t in add_cols) else set_for(data, t)
        targets.append(((s, t), s, data.T[t].values[rows]))
    return X_sets, targets


def residual_pair(cf, rep, data, treatment, outcome, add=False):
    s = treatment if add else set_for(data, treatment)
    return cf["res"][(rep, (s, outcome))], cf["res"][(rep, (s, treatment))]


# ---------------------------------------------------------------------------
# Main effects
# ---------------------------------------------------------------------------

def fit_main(data, design, learner="stacking4h", n_jobs=-1, verbose=True,
             treatments=None, extra_targets=()):
    """
    extra_targets: further (key, x_set_name, y) targets fitted with the same
    partitions, e.g. the fertilisation proxy on the common adjustment set.
    """
    X_sets, targets = main_targets(data, treatments=treatments)
    targets = list(targets) + list(extra_targets)
    return crossfit(X_sets, targets, design.split_sets, learner=learner,
                    n_jobs=n_jobs, verbose=verbose, label="nuisance")


def nuisance_summary(data, cf, n_reps):
    rows = []
    for (rep, key), r2 in cf["r2"].items():
        s, var = key
        role = "treatment" if var in data.T.columns else "outcome"
        base = cf["base_r2"].get((rep, key), {})
        rows.append({"adjustment_set": s, "variable": var, "role": role,
                     "rep": rep, "oof_r2": r2, **{f"r2_{k}": v for k, v in base.items()}})
    long = pd.DataFrame(rows)
    agg = (long.groupby(["adjustment_set", "variable", "role"])
               .agg(oof_r2_median=("oof_r2", "median"),
                    oof_r2_min=("oof_r2", "min"),
                    oof_r2_max=("oof_r2", "max"))
               .reset_index())
    base_cols = [c for c in long.columns if c.startswith("r2_")]
    if base_cols:
        b = long.groupby(["adjustment_set", "variable"])[base_cols].median().reset_index()
        agg = agg.merge(b, on=["adjustment_set", "variable"], how="left")
    agg["one_minus_r2"] = 1 - agg["oof_r2_median"]
    return agg, long


def effects_table(data, cf, design, alpha=0.05, wcb_draws=1999, verbose=True,
                  treatments=None):
    cell = data.cell_id.values
    block = design.block_id
    n_reps = len(design.split_sets)
    rows, per_rep = [], []
    for t in (treatments or data.T.columns):
        for o in data.Y.columns:
            th, se_b, se_c, se_h, gb, gc, vshare, wcb = [], [], [], [], [], [], [], []
            for r in range(n_reps):
                u, v = residual_pair(cf, r, data, t, o)
                inf = plr_inference(u, v, cell=cell, block=block)
                th.append(inf["theta"]); se_b.append(inf["se_block"])
                se_c.append(inf["se_cell"]); se_h.append(inf["se_hc"])
                gb.append(inf["G_block"]); gc.append(inf["G_cell"])
                vshare.append(float(np.var(v) / max(np.var(data.T[t].values), 1e-18)))
                if wcb_draws and np.isfinite(inf["theta"]):
                    wcb.append(wild_cluster_bootstrap_p(u, v, block, B=wcb_draws, seed=r)[0])
                per_rep.append({"treatment": t, "outcome": o, "rep": r, **inf})
            theta, se = aggregate_repeats(th, se_b)
            _, se_cell = aggregate_repeats(th, se_c)
            _, se_hc = aggregate_repeats(th, se_h)
            G = int(np.median(gb))
            lo, hi, p = t_interval(theta, se, G, alpha)
            u0, v0 = residual_pair(cf, 0, data, t, o)
            sc = effect_scales(theta, lo, hi, data.T[t].values, v0, data.Y[o].values)
            ev = evalue_row(theta, lo, hi, sc["sd_T"], sc["sd_Y"])
            share = float(np.median(vshare))
            row = {"treatment": t, "outcome": o, "theta": theta, "se_block": se,
                   "ci_low": lo, "ci_high": hi, "p_block": p,
                   "p_wild_cluster": float(np.median(wcb)) if wcb else np.nan,
                   "se_cell": se_cell, "se_hc": se_hc,
                   "G_block": G, "G_cell": int(np.median(gc)),
                   "theta_rep_min": float(np.nanmin(th)), "theta_rep_max": float(np.nanmax(th)),
                   "n_reps": n_reps, "n_records": int(len(cell)),
                   "n_cells": int(pd.Series(cell).nunique()),
                   "resid_share_T": share,
                   "weak_residual_variation": bool(share < 0.05),
                   **sc, "evalue_per_sd": ev["evalue"], "evalue_ci_per_sd": ev["evalue_ci"]}
            rows.append(row)
            if verbose:
                print(f"  {t:20s} -> {o:14s} theta={theta:+.4g} "
                      f"[{lo:+.4g}, {hi:+.4g}] (block SE {se:.3g}, G={G}; "
                      f"cell SE {se_cell:.3g}; HC SE {se_hc:.3g}) "
                      f"per SD {sc['effect_per_sd']:+.4g}  resid share {share:.2f}",
                      flush=True)
    return pd.DataFrame(rows), pd.DataFrame(per_rep)
