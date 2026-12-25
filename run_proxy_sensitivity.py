"""
run_proxy_sensitivity.py
------------------------
Sensitivity of the average associations to the proxy thresholds, clipping
values, sample restriction and imputation (R2.13), and decomposition of
the change from the submitted (v1) to the revised (v2) specification.

Each variant changes ONE setting relative to the v2 defaults and is
estimated with the same spatial blocks, a fast learner (histogram gradient
boosting) and one partition, so the variants are comparable with each
other; absolute values differ slightly from the main run, which uses the
stacking ensemble and repeated partitions.

    python run_proxy_sensitivity.py \\
        --input dml_inputs/paphos_100m_v2_all_seasons.csv \\
        --output-dir dml_outputs_paphos_100m_v2/sensitivity --block-km 2

Output: proxy_sensitivity.csv (long) and proxy_sensitivity_wide.csv
(theta per variant, one column per treatment-outcome pair).
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from dml import proxies as P
from dml.data import load_parcel_data
from dml.estimator import build_design, fit_main, effects_table


def variants():
    d = P.ProxySpec()
    v = [("default", {}, {})]
    one = [
        ("irrigation: radar wetting share, 2 dB", {"irr_mode": "radar", "wet_db": 2}),
        ("irrigation: radar wetting share, 3 dB", {"irr_mode": "radar", "wet_db": 3}),
        ("sowing: onset delta 0.05", {"onset_delta": 0.05}),
        ("sowing: onset delta 0.15", {"onset_delta": 0.15}),
        ("cover: radar VH-VV >= -7.4 dB (median)", {"cover_vhvv_db": -7.4}),
        ("cover: radar VH-VV >= -6.6 dB (90th pct)", {"cover_vhvv_db": -6.6}),
        ("cover: optical summer NDVI >= 0.25", {"cover_mode": "optical"}),
        ("fertilisation: CCCI envelope q 0.02/0.98", {"ccci_q": (0.02, 0.98)}),
        ("fertilisation: CCCI envelope q 0.10/0.90", {"ccci_q": (0.10, 0.90)}),
        ("fertilisation: CCCI not clipped", {"ccci_clip": False}),
        ("fertilisation: NDVI not in adjustment set", {"fert_condition_on_ndvi": False}),
        ("rotation: at least 4 months", {"rot_min_months": 4}),
        ("outcomes: peak EVI needs 3 clear obs", {"peak_min_obs": 3}),
        ("outcomes: integral needs 3 months", {"integral_min_months": 3}),
    ]
    for name, kw in one:
        v.append((name, kw, {}))
    v += [
        ("sample: cropland fraction >= 0.3", {}, {"min_cropland": 0.3}),
        ("sample: cropland fraction >= 0.7", {}, {"min_cropland": 0.7}),
        ("sample: annual crops only (WorldCereal temporary crops >= 0.5)", {},
         {"crop_source": "worldcereal"}),
        ("sample: tree cover < 0.1", {}, {"max_tree": 0.1}),
        ("sample: winter cereals only (WorldCereal winter cereals >= 0.5)", {},
         {"crop_source": "wintercereals"}),
        ("sample: pure cells (annual crops >= 0.9, tree cover < 0.05)", {},
         {"crop_source": "worldcereal", "min_cropland": 0.9, "max_tree": 0.05}),
        ("sample: pure cereal cells (winter cereals >= 0.9, tree cover < 0.05)", {},
         {"crop_source": "wintercereals", "min_cropland": 0.9, "max_tree": 0.05}),
        ("sample: annual crops and tree cover < 0.1", {},
         {"crop_source": "worldcereal", "max_tree": 0.1}),
        ("imputation: whole-sample median", {}, {"impute": "median"}),
        ("adjustment set: v1 (full-period harmonics, soil, terrain)", {}, {"x_spec": "legacy"}),
        ("proxies: v1 definitions, v2 adjustment set", {}, {"spec": "legacy", "x_spec": "v2",
                                                             "min_cropland": 0.5}),
        ("proxies and adjustment set: v1 (same rows)", {}, {"spec": "legacy",
                                                            "x_spec": "legacy",
                                                            "min_cropland": 0.5}),
    ]
    return v


def main():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--input", "-i", required=True)
    p.add_argument("--output-dir", "-o", required=True)
    p.add_argument("--block-km", type=float, default=None,
                   help="Default: block_km from <output-dir>/../run_manifest.json, else 2.")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--learner", default="hgb")
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--only", nargs="*", default=None,
                   help="Run only variants whose name contains one of these strings.")
    p.add_argument("--outcomes", nargs="+", default=None,
                   help="Outcome subset, as in run_dml.py --outcomes.")
    a = p.parse_args()

    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    block_km = a.block_km
    if block_km is None:
        man = out.parent / "run_manifest.json"
        block_km = json.loads(man.read_text()).get("block_km", 2.0) if man.exists() else 2.0
    print(f"[sensitivity] block side {block_km} km, learner {a.learner}", flush=True)

    df = pd.read_csv(a.input)
    rows = []
    todo = [v for v in variants()
            if not a.only or any(s.lower() in v[0].lower() for s in a.only)]
    t0 = time.time()
    for i, (name, kw, load_kw) in enumerate(todo, 1):
        print(f"\n[sensitivity] {i}/{len(todo)}  {name}", flush=True)
        spec = replace(P.ProxySpec(), **kw)
        try:
            data = load_parcel_data(None, df=df, proxy_spec=spec, verbose=False,
                                    outcomes=a.outcomes, **{"spec": "v2", **load_kw})
            design = build_design(data, block_km=block_km, k=a.k, n_reps=1, seed=0)
            cf = fit_main(data, design, learner=a.learner, n_jobs=a.n_jobs, verbose=False)
            ate, _ = effects_table(data, cf, design, wcb_draws=0, verbose=False)
        except Exception as exc:
            print(f"    failed: {exc}")
            continue
        ate.insert(0, "variant", name)
        ate["setting"] = json.dumps({**kw, **load_kw}, default=str)
        rows.append(ate[["variant", "setting", "treatment", "outcome", "theta", "ci_low",
                         "ci_high", "effect_per_sd", "std_effect_per_sd", "resid_share_T",
                         "n_records", "n_cells"]])
        print(ate[["treatment", "outcome", "theta", "ci_low", "ci_high"]]
              .round(4).to_string(index=False), flush=True)
        print(f"    elapsed {(time.time() - t0) / 60:.1f} min", flush=True)
        pd.concat(rows).to_csv(out / "proxy_sensitivity.csv", index=False)

    if rows:
        long = pd.concat(rows)
        long["pair"] = long["treatment"] + " -> " + long["outcome"]
        wide = long.pivot_table(index="variant", columns="pair", values="std_effect_per_sd",
                                sort=False)
        wide.to_csv(out / "proxy_sensitivity_wide.csv")
        print(f"\n[sensitivity] written: {out / 'proxy_sensitivity.csv'}")


if __name__ == "__main__":
    main()
