"""
run_dml.py
----------
Estimation entry point of pipeline v2 (revised analysis).

    python run_dml.py --input dml_inputs/paphos_100m_v2_all_seasons.csv \\
        --output-dir dml_outputs_paphos_100m_v2 --scale-m 100 --country cyprus

Stages (each prints its progress live)
    1  data: v2 proxies, cropland sample, spatial imputation
       -> sample_flow.csv, missingness.csv, imputation.csv, proxy_info.json
    2  proxy checks -> proxy_windows.csv, proxy_validation.csv,
       treatment_correlations.csv, diagnostics_circularity.csv
    3  block size from residual variograms (unless --block-km is given)
       -> variogram_ranges.csv, variograms.png
    4  repeated spatially blocked cross-fitting -> nuisance_r2.csv,
       nuisance_r2_by_partition.csv
    5  average associations with block-clustered inference -> ate_results.csv,
       ate_by_partition.csv
    6  diagnostics: permutation placebo, future-treatment placebo, block
       subsampling, omitted-variable sensitivity (and optionally a refit
       placebo and the random-covariate check) -> robustness_*.csv
    7  conditional estimates without coordinates, calibration tests ->
       cate_summary.csv, heterogeneity_tests.csv, gates.csv, cells/*.csv, maps/
    8  run record -> run_manifest.json, learner_settings.json, RESULTS.md

The v1 entry point is run_dml_legacy.py. "--spec legacy" here estimates the
v1 proxies with the v2 design (same rows, new inference), which isolates the
effect of the new proxy definitions.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from dml import proxies as P
from dml.data import load_parcel_data
from dml.estimator import (build_design, fit_main, effects_table, nuisance_summary,
                           main_targets)
from dml.folds import (local_xy_km, empirical_variogram, fit_exponential_range,
                       choose_block_km, make_blocks, block_fold_assignments,
                       splits_from_folds)
from dml.nuisance import crossfit, learner_settings, LEARNERS
from dml import refutation as R
from dml import heterogeneity as H
from dml.validation import (proxy_validation, treatment_correlations,
                            outcome_treatment_correlations)


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="ENFIELD pipeline v2: DML on Earth-observation proxies",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--input", "-i", required=True)
    p.add_argument("--output-dir", "-o", default="dml_outputs_v2")
    p.add_argument("--spec", choices=["v2", "legacy"], default="v2",
                   help="Proxy definitions.")
    p.add_argument("--x-spec", choices=["v2", "legacy"], default=None,
                   help="Adjustment set (default: same as --spec).")
    p.add_argument("--season", type=int, default=None)
    p.add_argument("--min-cropland", type=float, default=None,
                   help="Cropland fraction restriction (default 0.5 for v2, 0 for legacy).")
    p.add_argument("--max-water", type=float, default=0.5)
    p.add_argument("--impute", choices=["spatial", "median"], default="spatial")
    p.add_argument("--max-rows", type=int, default=None)
    p.add_argument("--outcomes", nargs="+", default=None,
                   help="Estimate only these outcomes; the sample then requires only "
                        "these to be observed (e.g. --outcomes peak_evi ndvi_integral).")

    g = p.add_argument_group("learners and design")
    g.add_argument("--learner", default="stacking4h", choices=list(LEARNERS))
    g.add_argument("--refute-learner", default="hgb", choices=list(LEARNERS),
                   help="Learner for refits in the diagnostics (benchmarks, "
                        "subsampling, lead placebo).")
    g.add_argument("--lead-learner", default=None, choices=list(LEARNERS),
                   help="Learner of the future-treatment placebo (default: --refute-learner).")
    g.add_argument("--lead-reps", type=int, default=1,
                   help="Partitions of the future-treatment placebo; > 1 aggregates as the "
                        "main estimate does.")
    g.add_argument("--folds", choices=["blocks", "tiles"], default="blocks")
    g.add_argument("--block-km", default="auto",
                   help="Block side in km, or 'auto' (from residual variograms).")
    g.add_argument("--k", type=int, default=5, help="Folds per partition.")
    g.add_argument("--reps", type=int, default=5, help="Random partitions.")
    g.add_argument("--buffer-blocks", type=int, default=0)
    g.add_argument("--grid-rows", type=int, default=4, help="--folds tiles only")
    g.add_argument("--grid-cols", type=int, default=6, help="--folds tiles only")
    g.add_argument("--n-jobs", type=int, default=-1)
    g.add_argument("--seed", type=int, default=0)

    q = p.add_argument_group("proxy thresholds (v2)")
    q.add_argument("--irr-mode", choices=["summer_ndvi", "radar"], default="summer_ndvi")
    q.add_argument("--wet-db", type=int, default=3)
    q.add_argument("--onset-delta", type=float, default=0.10)
    q.add_argument("--cover-mode", choices=["radar", "optical", "optical_screened"],
                   default="radar")
    q.add_argument("--cover-ndvi", type=float, default=0.25)
    q.add_argument("--cover-vhvv-db", type=float, default=-7.0)
    q.add_argument("--ccci-q", type=float, nargs=2, default=[0.05, 0.95])
    q.add_argument("--no-ccci-clip", action="store_true")
    q.add_argument("--no-fert-ndvi-adjust", action="store_true",
                   help="Do not add same-window NDVI to the adjustment set of "
                        "the fertilisation proxy.")

    c = p.add_argument_group("diagnostics")
    c.add_argument("--n-perm", type=int, default=1000)
    c.add_argument("--n-placebo-refit", type=int, default=0)
    c.add_argument("--n-subsets", type=int, default=20)
    c.add_argument("--wcb-draws", type=int, default=1999)
    c.add_argument("--no-lead", action="store_true")
    c.add_argument("--no-ovb", action="store_true")
    c.add_argument("--random-covariate", action="store_true")
    c.add_argument("--no-refute", action="store_true", help="Skip stage 6.")

    h = p.add_argument_group("conditional estimates and maps")
    h.add_argument("--no-cate", action="store_true")
    h.add_argument("--cate-coords", action="store_true",
                   help="Add coordinates to the forest's effect modifiers (v1 behaviour).")
    h.add_argument("--cate-trees", type=int, default=500)
    h.add_argument("--cate-cal-trees", type=int, default=200)
    h.add_argument("--no-calibration", action="store_true")
    h.add_argument("--no-maps", action="store_true")
    h.add_argument("--no-geotiff", action="store_true")
    h.add_argument("--scale-m", type=int, default=100)
    h.add_argument("--country", default=None)

    p.add_argument("--fast", action="store_true",
                   help="Quick check: hgb learner, 2 partitions, few draws.")
    a = p.parse_args(argv)
    if a.fast:
        a.learner, a.reps, a.n_perm, a.n_subsets = "hgb", 2, 200, 3
        a.wcb_draws, a.cate_trees, a.cate_cal_trees = 499, 100, 50
    return a


def _banner(msg):
    print(f"\n{'=' * 72}\n  {msg}\n{'=' * 72}\n", flush=True)


def _proxy_spec(a):
    return P.ProxySpec(irr_mode=a.irr_mode, wet_db=a.wet_db, onset_delta=a.onset_delta,
                       cover_mode=a.cover_mode, cover_ndvi=a.cover_ndvi,
                       cover_vhvv_db=a.cover_vhvv_db, ccci_q=tuple(a.ccci_q),
                       ccci_clip=not a.no_ccci_clip,
                       fert_condition_on_ndvi=not a.no_fert_ndvi_adjust)


def pilot_block_size(data, k, n_jobs, out_dir, seed=0, verbose=True):
    """
    Residual autocorrelation ranges of every nuisance target, from a quick
    histogram-boosting cross-fit on 1 km blocks, and the block size derived
    from them (folds.choose_block_km).
    """
    lon = data.coords["longitude"].values
    lat = data.coords["latitude"].values
    bid, bi, bj = make_blocks(lon, lat, 1.0)
    folds = block_fold_assignments(bid, k=k, n_reps=1, seed=seed)[0]
    X_sets, targets = main_targets(data)
    cf = crossfit(X_sets, targets, [splits_from_folds(folds)], learner="hgb",
                  n_jobs=n_jobs, verbose=verbose, label="pilot")
    x, y = local_xy_km(lon, lat)
    season = data.meta["season_year"].values
    rows, curves = [], {}
    for (rep, key), res in cf["res"].items():
        parts = []
        for s in np.unique(season):
            m = season == s
            parts.append(empirical_variogram(x[m], y[m], res[m], seed=seed))
        vg = pd.concat(parts)
        vg["gw"] = vg["gamma"] * vg["n_pairs"]
        vg = vg.groupby("dist_km", as_index=False).agg(gw=("gw", "sum"), n_pairs=("n_pairs", "sum"))
        vg["gamma"] = vg["gw"] / vg["n_pairs"]
        fit = fit_exponential_range(vg)
        rows.append({"adjustment_set": key[0], "variable": key[1], **fit})
        curves[key] = (vg, fit)
    rng = pd.DataFrame(rows)
    block_km, note = choose_block_km(rng["range_km"].values, x, y, k=k)
    rng.to_csv(out_dir / "variogram_ranges.csv", index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        n = len(curves)
        cols = 4
        fig, axes = plt.subplots(int(np.ceil(n / cols)), cols,
                                 figsize=(3.2 * cols, 2.6 * np.ceil(n / cols)),
                                 squeeze=False)
        for ax, (key, (vg, fit)) in zip(axes.ravel(), curves.items()):
            ax.plot(vg["dist_km"], vg["gamma"], "o", ms=3, color="#3b6ea5")
            if np.isfinite(fit["a_km"]):
                h = np.linspace(0, vg["dist_km"].max(), 100)
                ax.plot(h, fit["nugget"] + fit["psill"] * (1 - np.exp(-h / fit["a_km"])),
                        color="#c0392b", lw=1)
            ax.axvline(fit["range_km"], color="grey", ls=":", lw=1)
            ax.axvline(block_km, color="black", ls="--", lw=1)
            ax.set_title(f"{key[1]}" + (f" [{key[0]}]" if key[0] != "base" else ""), fontsize=8)
            ax.set_xlabel("distance (km)", fontsize=7)
            ax.tick_params(labelsize=7)
        for ax in axes.ravel()[n:]:
            ax.set_visible(False)
        fig.suptitle(f"Residual semivariograms; dotted: practical range, "
                     f"dashed: block side {block_km:.1f} km", fontsize=9)
        fig.tight_layout()
        fig.savefig(out_dir / "variograms.png", dpi=150)
        plt.close(fig)
    except Exception as exc:
        print(f"[variogram] plot skipped ({exc})")
    if verbose:
        print(rng[["adjustment_set", "variable", "range_km", "method"]].to_string(index=False))
        print(f"[variogram] block side {block_km:.1f} km ({note})", flush=True)
    return block_km, note


def write_manifest(a, out_dir, data, extra):
    import hashlib
    import platform
    import subprocess
    import datetime

    def _ver(mod):
        try:
            return __import__(mod).__version__
        except Exception:
            return None

    def _sha(path):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                text=True, cwd=Path(__file__).parent).stdout.strip() or None
    except Exception:
        commit = None
    m = {"written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
         "git_commit": commit, "args": vars(a),
         "input_sha256": _sha(a.input) if Path(a.input).is_file() else None,
         "n_records": int(len(data.X)), "n_unique_cells": int(data.cell_id.nunique()),
         "seasons": sorted(int(s) for s in data.meta["season_year"].unique()),
         "adjustment_set": data.x_groups, "treatment_specific_covariates": data.extra_x,
         "python": platform.python_version(),
         "versions": {k: _ver(k) for k in ["numpy", "pandas", "sklearn", "scipy",
                                           "econml", "catboost", "joblib"]},
         **extra}
    (out_dir / "run_manifest.json").write_text(json.dumps(m, indent=2, default=str))


def results_markdown(out_dir, data, ate, summary, design, het=None):
    lines = ["# Results summary", "",
             f"Records {len(data.X):,}; unique cells {data.cell_id.nunique():,}; "
             f"seasons {sorted(int(s) for s in data.meta['season_year'].unique())}; "
             f"spec {data.spec}, adjustment set {data.x_spec}.",
             f"Folds: {design.folds}, block {design.block_km:.1f} km, K={design.k}, "
             f"partitions={len(design.split_sets)}.", "",
             "Estimates are associations between satellite proxies under the "
             "stated assumptions, not measured effects of management on yield.", "",
             "| Treatment | Outcome | theta | 95% CI (block-clustered) | per SD of T | "
             "std. effect | p (block) | p (wild) |", "|---|---|---|---|---|---|---|---|"]
    for _, r in ate.iterrows():
        lines.append(f"| {r['treatment']} | {r['outcome']} | {r['theta']:+.4g} | "
                     f"[{r['ci_low']:+.4g}, {r['ci_high']:+.4g}] | {r['effect_per_sd']:+.4g} | "
                     f"{r['std_effect_per_sd']:+.3f} | {r['p_block']:.3g} | "
                     f"{r['p_wild_cluster']:.3g} |")
    if summary is not None:
        try:
            tab = summary.round(4).to_markdown(index=False)
        except ImportError:                       # tabulate not installed
            tab = "```\n" + summary.round(4).to_string(index=False) + "\n```"
        lines += ["", "## Diagnostics", "", tab]
    if het is not None:
        lines += ["", "## Heterogeneity calibration (BLP)", "",
                  het.round(4).to_string(index=False)]
    (out_dir / "RESULTS.md").write_text("\n".join(lines))


def main(argv=None):
    a = parse_args(argv)
    t0 = time.time()
    out = Path(a.output_dir)
    (out / "cells").mkdir(parents=True, exist_ok=True)
    print(f"[pipeline] ENFIELD v2 estimation  input={a.input}  output={out}", flush=True)

    # ---------------------------------------------------------------- 1
    _banner("Stage 1/8: data, proxies and sample")
    pspec = _proxy_spec(a)
    data = load_parcel_data(a.input, spec=a.spec, x_spec=a.x_spec,
                            season_year=a.season, proxy_spec=pspec,
                            min_cropland=a.min_cropland, max_water=a.max_water,
                            impute=a.impute, max_rows=a.max_rows,
                            outcomes=a.outcomes)
    data.flow.to_csv(out / "sample_flow.csv", index=False)
    data.missingness.to_csv(out / "missingness.csv", index=False)
    data.imputation.to_csv(out / "imputation.csv", index=False)
    (out / "proxy_info.json").write_text(json.dumps(data.proxy_info, indent=2, default=str))

    # ---------------------------------------------------------------- 2
    _banner("Stage 2/8: proxy provenance and checks")
    P.proxy_windows_table(a.spec).to_csv(out / "proxy_windows.csv", index=False)
    pv = proxy_validation(data, pspec)
    pv.to_csv(out / "proxy_validation.csv", index=False)
    treatment_correlations(data).to_csv(out / "treatment_correlations.csv")
    outcome_treatment_correlations(data).to_csv(out / "diagnostics_circularity.csv", index=False)
    if len(pv):
        print(pv.to_string(index=False))

    # ---------------------------------------------------------------- 3
    _banner("Stage 3/8: spatial blocks")
    if a.folds == "tiles":
        block_km, note = 2.0, "tiles (v1 design); blocks used only for clustering"
        if a.block_km != "auto":
            block_km = float(a.block_km)
    elif a.block_km == "auto":
        block_km, note = pilot_block_size(data, a.k, a.n_jobs, out, seed=a.seed)
    else:
        block_km, note = float(a.block_km), "user-specified"
    design = build_design(data, block_km=block_km, k=a.k, n_reps=a.reps, seed=a.seed,
                          buffer_blocks=a.buffer_blocks, folds=a.folds,
                          grid_rows=a.grid_rows, grid_cols=a.grid_cols)
    n_blocks = int(len(np.unique(design.block_id)))
    print(f"[design] {design.folds}: block {block_km:.1f} km, {n_blocks} blocks, "
          f"K={design.k}, partitions={len(design.split_sets)}, "
          f"buffer={design.buffer_blocks} ({note})", flush=True)

    # ---------------------------------------------------------------- 4
    _banner(f"Stage 4/8: nuisance models ({a.learner})")
    cf = fit_main(data, design, learner=a.learner, n_jobs=a.n_jobs)
    r2, r2_long = nuisance_summary(data, cf, len(design.split_sets))
    r2.to_csv(out / "nuisance_r2.csv", index=False)
    r2_long.to_csv(out / "nuisance_r2_by_partition.csv", index=False)
    print(r2.round(3).to_string(index=False))

    # ---------------------------------------------------------------- 5
    _banner("Stage 5/8: average associations")
    ate, per_rep = effects_table(data, cf, design, wcb_draws=a.wcb_draws)
    ate.to_csv(out / "ate_results.csv", index=False)
    per_rep.to_csv(out / "ate_by_partition.csv", index=False)

    # ---------------------------------------------------------------- 6
    summary = None
    if not a.no_refute:
        _banner("Stage 6/8: diagnostics")
        R.CRITERIA.to_csv(out / "robustness_criteria.csv", index=False)
        split = R.split_stability(ate)
        split.to_csv(out / "robustness_split_stability.csv", index=False)
        print(f"[checks] permutation placebo, {a.n_perm} draws per pair...", flush=True)
        perm = R.permutation_placebo(data, cf, ate, B=a.n_perm, seed=a.seed)
        perm.to_csv(out / "robustness_permutation.csv", index=False)

        print(f"[checks] reference fit with {a.refute_learner}...", flush=True)
        X_sets, targets = main_targets(data)
        cf_ref = crossfit(X_sets, targets, [design.split_sets[0]],
                          learner=a.refute_learner, n_jobs=a.n_jobs, label="reference")
        rp = R.refit_placebo(data, design, cf_ref, a.refute_learner, n=a.n_placebo_refit,
                             seed=a.seed, n_jobs=a.n_jobs)
        if rp is not None:
            rp.to_csv(out / "robustness_placebo_refit.csv", index=False)
        lead = None
        if not a.no_lead and data.meta["season_year"].nunique() > 1:
            lead = R.lead_placebo(data, design, a.lead_learner or a.refute_learner, ate,
                                  n_jobs=a.n_jobs, reps=a.lead_reps)
            if lead is not None:
                lead.to_csv(out / "robustness_lead_placebo.csv", index=False)
        subs = R.block_subsampling(data, design, a.refute_learner, n=a.n_subsets,
                                   seed=a.seed, n_jobs=a.n_jobs, cf_ref=cf_ref)
        if subs is not None:
            subs.to_csv(out / "robustness_block_subsampling.csv", index=False)
        rv = None
        if not a.no_ovb:
            rv, bench = R.ovb_sensitivity(data, design, cf, cf_ref, ate,
                                          a.refute_learner, n_jobs=a.n_jobs)
            rv.to_csv(out / "sensitivity_robustness_values.csv", index=False)
            if bench is not None:
                bench.to_csv(out / "sensitivity_benchmarks.csv", index=False)
        if a.random_covariate:
            R.random_covariate(data, design, a.refute_learner, ate,
                               n_jobs=a.n_jobs).to_csv(out / "robustness_random_covariate.csv",
                                                       index=False)
        summary = R.summary_table(ate, split, perm, lead, subs, rv)
        summary.to_csv(out / "robustness_summary.csv", index=False)
        print(summary.round(4).to_string(index=False))

    # ---------------------------------------------------------------- 7
    het_df = None
    cate_results = []
    if not a.no_cate:
        _banner("Stage 7/8: conditional estimates (forest) and calibration")
        Xh = data.X
        if a.cate_coords:
            Xh = pd.concat([data.X, data.coords], axis=1)
        tests, gates_all, cs_rows = [], [], []
        from dml.estimator import residual_pair, set_for
        from dml.data import x_columns_for
        for t in data.T.columns:
            cols = x_columns_for(data, t) + (list(data.coords.columns) if a.cate_coords else [])
            Xt = Xh[cols].values
            for o in data.Y.columns:
                u, v = residual_pair(cf, 0, data, t, o)
                print(f"[cate] {t} -> {o}", flush=True)
                res = H.fit_cate(t, o, u, v, Xt, data.X.index,
                                 n_estimators=a.cate_trees, seed=a.seed, n_jobs=a.n_jobs)
                cate_results.append(res)
                row, cells = H.cell_summary(res, data.cell_id.values,
                                            data.meta["season_year"].values)
                row["theta_dml"] = float(ate.set_index(["treatment", "outcome"])
                                         .loc[(t, o), "theta"])
                cs_rows.append(row)
                cells.to_csv(out / "cells" / f"cate_cells_{t}__{o}.csv", index=False)
                if not a.no_calibration:
                    tau = H.crossfit_cate(u, v, Xt, design.split_sets[0],
                                          n_estimators=a.cate_cal_trees, seed=a.seed,
                                          n_jobs=a.n_jobs)
                    blp, gates = H.calibration_tests(u, v, tau, design.block_id)
                    tests.append({"treatment": t, "outcome": o, **blp})
                    gates.insert(0, "outcome", o)
                    gates.insert(0, "treatment", t)
                    gates_all.append(gates)
        pd.DataFrame(cs_rows).to_csv(out / "cate_summary.csv", index=False)
        if tests:
            het_df = pd.DataFrame(tests)
            het_df.to_csv(out / "heterogeneity_tests.csv", index=False)
            pd.concat(gates_all).to_csv(out / "gates.csv", index=False)
            print(het_df[["treatment", "outcome", "beta_differential", "beta_se",
                          "beta_p_one_sided"]].round(4).to_string(index=False))

        if not a.no_maps:
            try:
                from dml.maps import produce_all_maps
                compat = ate.rename(columns={"theta": "ATE", "se_block": "SE",
                                             "ci_low": "CI_low", "ci_high": "CI_high",
                                             "p_block": "p_value"})
                compat["significant"] = compat["p_value"] < 0.05
                produce_all_maps(SimpleNamespace(ate_table=compat, cate_results=cate_results),
                                 data, output_dir=out / "maps", scale_m=a.scale_m,
                                 export_geotiff=not a.no_geotiff, export_raw_proxies=True,
                                 publication_maps=True, country=a.country)
            except ImportError as exc:
                print(f"[maps] skipped: {exc}")

    # ---------------------------------------------------------------- 8
    _banner("Stage 8/8: run record")
    settings = {"main": learner_settings(a.learner),
                "refute": learner_settings(a.refute_learner),
                "final_stage": "partially linear, residual-on-residual (DML2), "
                               "median over partitions",
                "cate_forest": {"n_estimators": a.cate_trees, "min_samples_leaf": 10,
                                "honest": True, "coords": a.cate_coords,
                                "calibration_trees": a.cate_cal_trees}}
    (out / "learner_settings.json").write_text(json.dumps(settings, indent=2, default=str))
    write_manifest(a, out, data, {"block_km": design.block_km, "n_blocks": n_blocks,
                                  "proxy_spec": pspec.as_dict() if a.spec == "v2" else "legacy"})
    results_markdown(out, data, ate, summary, design, het_df)
    print(f"[pipeline] done in {(time.time() - t0) / 60:.1f} min -> {out.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
