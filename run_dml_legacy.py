"""
run_dml_legacy.py
-----------------
The v1.1.0 estimation entry point, kept unchanged so that the estimates of
the submitted manuscript can be reproduced (61-band legacy input, 4 x 6
leave-one-tile-out folds, EconML LinearDML final stage, five-repetition
checks). New analyses use run_dml.py.

Takes the tabular CSV produced by prepare_dml_input.py and runs the
full Double/Debiased ML pipeline end-to-end without any human
intervention when called with appropriate flags.

Execution order:
    1. Load and preprocess parcel/grid data
    2. Produce raw treatment proxy maps
    3. Pre-estimation diagnostics (overlap, balance, covariate shift)
    4. Fit nuisance models with geographic cross-fitting
    5. Write per-learner R2 metrics to learner_metrics.csv
    6. Post-estimation residual orthogonality check
    7. Estimate ATE and CATE for all treatment-outcome pairs
    8. Refutation tests (placebo, random confounder, subset stability,
       E-value sensitivity bounds)
    9. Produce and export all effect maps + raw proxy maps

Run from the repository root, e.g. for Paphos at 100 m:

    python run_dml.py --input dml_inputs/paphos_100m_all_seasons.csv \\
        --learner stacking4 --scale-m 100 --country cyprus \\
        --output-dir dml_outputs_paphos_100m

See README.md for the full command used for the Paphos analysis.
"""

import argparse
import sys
import time
from pathlib import Path

from dml.data_legacy import load_parcel_data
from dml.diagnostics import run_all_diagnostics
from dml.nuisance    import fit_nuisance_models, nuisance_r2
from dml.estimator_legacy import fit_all_effects
from dml.diagnostics import check_circularity
from dml.refutation_legacy import run_all_refutations
from dml.maps        import produce_all_maps, plot_raw_treatment_maps


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="ENFIELD: causal ML estimation from Earth observation proxies",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Path to CSV produced by prepare_dml_input.py",
    )
    parser.add_argument(
        "--output-dir", "-o",
        default="dml_outputs",
        help="Output directory for maps, CSVs, and reports",
    )
    parser.add_argument(
        "--season",
        type=int,
        default=None,
        help="Filter to a single season year (e.g. 2021). Uses all if omitted.",
    )
    parser.add_argument(
        "--learner",
        default="stacking4",
        choices=["rf", "gbm", "elasticnet", "catboost",
                 "stacking", "stacking4"],
        help=(
            "Nuisance model learner. "
            "stacking4 (default) = RF + GBM + ElasticNet + CatBoost. "
            "Use rf for fast verification runs."
        ),
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="Parallel workers for nuisance fitting (-1 = all cores).",
    )
    parser.add_argument(
        "--grid-rows",
        type=int,
        default=4,
        help="Spatial cross-fitting fold grid rows.",
    )
    parser.add_argument(
        "--grid-cols",
        type=int,
        default=6,
        help="Spatial cross-fitting fold grid columns.",
    )
    parser.add_argument(
        "--n-placebo",
        type=int,
        default=20,
        help="Number of placebo permutations for refutation.",
    )
    parser.add_argument(
        "--n-subsets",
        type=int,
        default=10,
        help="Number of 80% subsets for subset-stability refutation.",
    )
    parser.add_argument(
        "--scale-m",
        type=int,
        default=1000,
        help="Grid resolution in metres (used for GeoTIFF rasterisation).",
    )
    parser.add_argument(
        "--no-cate",
        action="store_true",
        help="Skip CausalForestDML CATE estimation (ATE only, much faster).",
    )
    parser.add_argument(
        "--no-refute",
        action="store_true",
        help="Skip refutation tests.",
    )
    parser.add_argument(
        "--no-maps",
        action="store_true",
        help="Skip all map production.",
    )
    parser.add_argument(
        "--no-raw-maps",
        action="store_true",
        help="Skip raw treatment proxy maps only (keep CATE maps).",
    )
    parser.add_argument(
        "--no-geotiff",
        action="store_true",
        help="Skip GeoTIFF export (PNG maps only).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run diagnostics only, skip nuisance fitting and estimation.",
    )
    parser.add_argument(
        "--country",
        default=None,
        help="Country for the map inset (e.g. cyprus, italy, spain). "
             "If omitted, inferred from the AOI centroid.",
    )
    parser.add_argument(
        "--second-stage",
        choices=["insample", "identity"],
        default="insample",
        help="insample (default, used for the Paphos analysis): EconML partials X out "
             "of the cross-fitted residuals once more, in-sample. identity: "
             "residuals enter the final stage unchanged (sensitivity check).",
    )
    parser.add_argument(
        "--refute-learner",
        default=None,
        help="Learner for the placebo and subset-stability refits "
             "(default: same as --learner). The random-confounder test "
             "always uses --learner.",
    )

    return parser.parse_args()


def _write_manifest(args, out_dir, data=None):
    """Record everything needed to tie an output folder to code and input."""
    import hashlib, json, platform, subprocess, datetime
    def _ver(mod):
        try:
            return __import__(mod).__version__
        except Exception:
            return None
    def _sha256(path):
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
    manifest = {
        "written_utc": datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "git_commit": commit,
        "args": vars(args),
        "input_sha256": _sha256(args.input) if Path(args.input).is_file() else None,
        "n_rows": int(len(data.X)) if data is not None else None,
        "n_unique_locations": (int(data.coords.round(6).drop_duplicates().shape[0])
                               if data is not None and len(data.coords.columns) == 2 else None),
        "n_seasons": (int(data.meta["season_year"].nunique())
                      if data is not None and "season_year" in data.meta.columns else None),
        "python": platform.python_version(),
        "versions": {m: _ver(m) for m in
                     ["numpy", "pandas", "sklearn", "econml", "dowhy", "catboost", "scipy"]},
    }
    with open(Path(out_dir) / "run_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    return manifest


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------

def _banner(msg):
    width = 70
    print(f"\n{'=' * width}")
    print(f"  {msg}")
    print(f"{'=' * width}\n")


def main():
    args     = parse_args()
    t_start  = time.time()
    out_dir  = Path(args.output_dir)
    maps_dir = out_dir / "maps"
    out_dir.mkdir(parents=True, exist_ok=True)
    maps_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[pipeline] ENFIELD causal ML: DML stage")
    print(f"  Input      : {args.input}")
    print(f"  Output dir : {out_dir}")
    print(f"  Learner    : {args.learner}")
    print(f"  n_jobs     : {args.n_jobs}")
    print(f"  n_placebo  : {args.n_placebo}")
    print(f"  n_subsets  : {args.n_subsets}")
    print(f"  Scale (m)  : {args.scale_m}")
    print(f"  CATE       : {'no' if args.no_cate else 'yes'}")
    print(f"  Refutation : {'no' if args.no_refute else 'yes'}")

    # ------------------------------------------------------------------ #
    # Stage 1: Load data                                                   #
    # ------------------------------------------------------------------ #
    _banner("Stage 1/7: Loading and preprocessing parcel data")
    data = load_parcel_data(
        args.input,
        season_year=args.season,
        verbose=True,
    )

    import dml.estimator_legacy as _estimator
    _estimator.SECOND_STAGE = args.second_stage
    manifest = _write_manifest(args, out_dir, data)
    print(f"[pipeline] Second stage : {args.second_stage}")
    print(f"[pipeline] Rows {manifest['n_rows']:,} = "
          f"{manifest['n_unique_locations']} unique locations x "
          f"{manifest['n_seasons']} season(s); manifest: {out_dir / 'run_manifest.json'}")

    # ------------------------------------------------------------------ #
    # Stage 2: Raw treatment proxy maps                 #
    # ------------------------------------------------------------------ #
    if not args.no_maps and not args.no_raw_maps:
        _banner("Stage 2/7: Raw treatment proxy maps (before DML)")
        plot_raw_treatment_maps(
            data,
            output_dir   = maps_dir,
            scale_m      = args.scale_m,
            export_geotiff = not args.no_geotiff,
            verbose      = True,
        )
    else:
        print("[pipeline] Skipping raw proxy maps.")

    if args.dry_run:
        _banner("Dry run requested: stopping after data load + raw maps.")
        sys.exit(0)

    # ------------------------------------------------------------------ #
    # Stage 3: Pre-estimation diagnostics                                  #
    # ------------------------------------------------------------------ #
    _banner("Stage 3/7: Pre-estimation diagnostics")
    run_all_diagnostics(data, verbose=True)

    # ------------------------------------------------------------------ #
    # Stage 4: Nuisance model fitting                                      #
    # ------------------------------------------------------------------ #
    _banner(f"Stage 4/7: Nuisance model fitting ({args.learner})")
    residuals = fit_nuisance_models(
        data,
        learner = args.learner,
        n_rows  = args.grid_rows,
        n_cols  = args.grid_cols,
        n_jobs  = args.n_jobs,
        verbose = True,
    )

    # ------------------------------------------------------------------ #
    # Stage 5: R2 diagnostics + learner_metrics.csv    #
    # ------------------------------------------------------------------ #
    _banner("Stage 5/7: Nuisance R2 diagnostics + learner comparison")
    nuisance_r2(
        data,
        residuals,
        output_dir = out_dir,   # writes r2_summary.csv + learner_metrics.csv
        verbose    = True,
    )

    # ------------------------------------------------------------------ #
    # Stage 6: DML estimation (ATE + CATE)                                 #
    # ------------------------------------------------------------------ #
    _banner("Stage 6/7: DML estimation (ATE and CATE)")
    effects = fit_all_effects(
        data,
        residuals,
        estimate_cate = not args.no_cate,
        verbose       = True,
    )

    # Save ATE table
    ate_path = out_dir / "ate_results.csv"
    effects.ate_table.to_csv(ate_path, index=False)
    print(f"[pipeline] ATE results saved: {ate_path}")
    print(effects.ate_table.to_string(index=False))

    # ------------------------------------------------------------------ #
    # Stage 7a: Refutation tests                                           #
    # ------------------------------------------------------------------ #
    if not args.no_refute:
        _banner("Stage 7a/7: Refutation tests")
        refutation_results = run_all_refutations(
            data,
            residuals,
            effects,
            n_placebo = args.n_placebo,
            n_subsets = args.n_subsets,
            learner   = args.learner,
            refute_learner = args.refute_learner,
            n_rows    = args.grid_rows,
            n_cols    = args.grid_cols,
            n_jobs    = args.n_jobs,
            verbose   = True,
        )
        for stem, attr in [
            ("refutation_placebo.csv",            "placebo_df"),
            ("refutation_random_confounder.csv",   "random_df"),
            ("refutation_subset_stability.csv",    "subset_df"),
            ("refutation_evalues.csv",             "evalue_df"),
        ]:
            df = getattr(refutation_results, attr, None)
            if df is not None:
                df.to_csv(out_dir / stem, index=False)
        print(f"[pipeline] Refutation CSVs saved to: {out_dir}")
    else:
        print("[pipeline] Refutation tests skipped.")

    # ------------------------------------------------------------------ #
    # Circularity report (treatment vs outcome shared optical basis)       #
    # ------------------------------------------------------------------ #
    try:
        circ_df = check_circularity(data, verbose=True)
        circ_df.to_csv(out_dir / "diagnostics_circularity.csv", index=False)
        print(f"[pipeline] Circularity CSV saved to: {out_dir}")
    except Exception as exc:
        print(f"[pipeline] Circularity check skipped ({exc}).")

    # ------------------------------------------------------------------ #
    # Stage 7b: Maps                                                       #
    # ------------------------------------------------------------------ #
    if not args.no_maps:
        _banner("Stage 7b/7: Map production")
        produce_all_maps(
            effects,
            data,
            output_dir      = maps_dir,
            scale_m         = args.scale_m,
            export_geotiff  = not args.no_geotiff,
            export_raw_proxies = False,   # already done in Stage 2
            publication_maps = True,
            country         = args.country,
            verbose         = True,
        )
    else:
        print("[pipeline] Map production skipped.")

    # ------------------------------------------------------------------ #
    # Summary                                                              #
    # ------------------------------------------------------------------ #
    elapsed = time.time() - t_start
    _banner(f"Pipeline complete in {elapsed:.1f} s")

    print(f"  Output directory : {out_dir.resolve()}")
    print(f"\n  Key output files:")
    for f in sorted(out_dir.glob("*.csv")):
        print(f"    {f.name}")
    for f in sorted(maps_dir.glob("*.png")):
        print(f"    maps/{f.name}")

    return 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    sys.exit(main())
