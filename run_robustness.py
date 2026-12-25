"""
run_robustness.py
-----------------
Robustness runs of the article (release 2.1.0). Everything uses the exported
table that produced the main results; no new Earth Engine export is needed.

    python run_robustness.py \\
        --input dml_inputs/paphos_100m_v2_all_seasons.csv \\
        --output-dir dml_outputs_paphos_100m_v2_robustness

Two samples, as in run_paphos_v2.sh:
    A  peak EVI and NDVI integral (plus the NDVI integral closed on 31 May)
    B  green-up rate

Stages (each writes its own file and is skipped when that file exists, so an
interrupted run continues where it stopped):

    main            reference fit; residuals kept for the post-estimation checks
    lead            future-treatment placebo with the main learner and all
                    partitions, for every treatment-outcome pair
    no_imputed      records with observed ERA5-Land variables only
    block4, block5  4 km and 5 km blocks, all pairs; block3 for irrigation
    controls        irrigation with the other four proxies in the adjustment set
    outcome_period  no covariate observed in the outcome period
    cereals         winter-cereal cells
    worldcover      cropland mask from WorldCover 2020 only
    combined        observed weather, 4 km blocks, other proxies controlled and
                    no outcome-period covariate, all at once
    origins         block side 2 to 5 km x four grid origins (fast learner)
    post            group contrasts, joint regression, within-cell slopes,
                    cluster length, Conley errors, score ranges, seasons
    proxy           what the irrigation proxy measures
    variation       where the variation that identifies the estimate lies
    forest          split drivers; forest on observed-weather records and
                    without the ERA5-Land variables; calibration, GATES
    layers          one row per grid cell for the maps

--learner hgb runs everything in well under an hour and is meant as a first
look; the article uses stacking4h. ROBUSTNESS.md collects the numbers.
"""

import argparse
import json
import os
import sys
import time
import traceback
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd

from dml import heterogeneity as H
from dml import robustness as RB
from dml.data import (load_parcel_data, x_columns_for, base_x_columns,
                      OUTCOME_PERIOD_X, ERA5_X)
from dml.estimator import (build_design, fit_main, effects_table, nuisance_summary,
                           residual_pair)
from dml.nuisance import LEARNERS
from dml.refutation import lead_placebo

OUTCOMES = {"A": ["peak_evi", "ndvi_integral", "ndvi_integral_may"],
            "B": ["greenup_rate"]}
IRR = "irrigation_proxy"

# name -> (load options, design options, treatments or None for all, samples)
SCENARIOS = OrderedDict([
    ("main",           ({}, {}, None, "AB")),
    ("no_imputed",     ({"exclude_imputed": "era5"}, {}, None, "AB")),
    ("block4",         ({}, {"block_km": 4.0}, None, "AB")),
    ("block5",         ({}, {"block_km": 5.0}, None, "AB")),
    ("block3",         ({}, {"block_km": 3.0}, [IRR], "A")),
    ("controls",       ({"control_other_treatments": True}, {}, [IRR], "A")),
    ("outcome_period", ({"drop_x": OUTCOME_PERIOD_X}, {}, [IRR], "A")),
    ("cereals",        ({"crop_source": "wintercereals"}, {}, [IRR], "A")),
    ("no_imputed_any", ({"exclude_imputed": "any"}, {}, [IRR], "A")),
    ("worldcover",     ({"crop_source": "worldcover"}, {}, [IRR], "A")),
    ("combined",       ({"exclude_imputed": "era5", "control_other_treatments": True,
                         "drop_x": OUTCOME_PERIOD_X}, {"block_km": 4.0}, [IRR], "A")),
])
LABELS = {
    "main": "reference (2 km blocks)",
    "no_imputed": "records with observed ERA5-Land variables only",
    "no_imputed_any": "records without any imputed covariate",
    "block3": "3 km blocks", "block4": "4 km blocks", "block5": "5 km blocks",
    "controls": "other four proxies in the adjustment set",
    "outcome_period": "no covariate from the outcome period",
    "cereals": "winter-cereal cells (WorldCereal >= 0.5)",
    "worldcover": "cropland from WorldCover 2020 only",
    "combined": "observed weather, 4 km blocks, other proxies controlled, "
                "no covariate from the outcome period",
}
KEEP_RESIDUALS = ("main", "no_imputed", "cereals")


def stamp():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{stamp()}] {msg}", flush=True)


class Run:
    def __init__(self, a):
        self.a = a
        self.out = Path(a.output_dir)
        for d in ("scenarios", "residuals", "forest"):
            (self.out / d).mkdir(parents=True, exist_ok=True)
        log(f"reading {a.input}")
        self.df = pd.read_csv(a.input)
        self.cache = {}

    # -- data -----------------------------------------------------------
    def data(self, sample, name="main"):
        key = (sample, name)
        if key not in self.cache:
            load_kw = SCENARIOS[name][0]
            self.cache = {k: v for k, v in self.cache.items() if k[1] == "main"}
            self.cache[key] = load_parcel_data(None, df=self.df, outcomes=OUTCOMES[sample],
                                               verbose=False, **load_kw)
        return self.cache[key]

    def design(self, data, name="main", reps=None, **kw):
        opt = {"block_km": self.a.block_km, "k": self.a.k,
               "n_reps": reps or self.a.reps, "seed": self.a.seed}
        opt.update(SCENARIOS[name][1])
        opt.update(kw)
        return build_design(data, **opt)

    # -- residual files -------------------------------------------------
    def res_path(self, name, sample):
        return self.out / "residuals" / f"{name}_{sample}.npz"

    def save_res(self, name, sample, cf, data, design):
        arr = {f"{r}|{k[0]}|{k[1]}": v.astype(np.float32) for (r, k), v in cf["res"].items()}
        np.savez_compressed(self.res_path(name, sample), row_index=data.X.index.values,
                            block_id=design.block_id, **arr)

    def load_res(self, name, sample):
        z = np.load(self.res_path(name, sample))
        res = {}
        for k in z.files:
            if "|" in k:
                r, s, v = k.split("|")
                res[(int(r), (s, v))] = z[k].astype(float)
        data = self.data(sample, name)
        if not np.array_equal(z["row_index"], data.X.index.values):
            raise RuntimeError(f"residuals {name}_{sample} do not match the current sample; "
                               "delete the output folder and start again")
        return {"res": res}, data

    # -- scenario fit ---------------------------------------------------
    def scenario(self, name, sample):
        f = self.out / "scenarios" / f"{name}_{sample}.csv"
        if f.exists():
            log(f"skip {name} {sample}")
            return
        t0 = time.time()
        treats = SCENARIOS[name][2] if self.a.irrigation_only_where_sufficient else None
        data = self.data(sample, name)
        design = self.design(data, name)
        nb = len(np.unique(design.block_id))
        log(f"start {name} {sample}: {len(data.X):,} records, {nb} blocks of "
            f"{design.block_km:g} km, {data.X.shape[1]} covariates, "
            f"treatments {treats or 'all'}")
        extra = []
        if name == "main":
            # fertilisation proxy on the common adjustment set, for joint_plr
            extra = [(("base", "fertilisation_proxy"), "base",
                      data.T["fertilisation_proxy"].values)]
        cf = fit_main(data, design, learner=self.a.learner, n_jobs=self.a.n_jobs,
                      treatments=treats, extra_targets=extra)
        ate, per = effects_table(data, cf, design, wcb_draws=self.a.wcb_draws,
                                 treatments=treats)
        for d in (ate, per):
            d.insert(0, "sample", sample)
            d.insert(0, "scenario", name)
        ate["label"] = LABELS[name]
        ate["block_km"] = design.block_km
        ate["n_covariates"] = data.X.shape[1]
        ate["learner"] = self.a.learner
        nuisance_summary(data, cf, len(design.split_sets))[0].to_csv(
            self.out / "scenarios" / f"{name}_{sample}_r2.csv", index=False)
        per.to_csv(self.out / "scenarios" / f"{name}_{sample}_by_partition.csv", index=False)
        data.flow.to_csv(self.out / "scenarios" / f"{name}_{sample}_flow.csv", index=False)
        if name in KEEP_RESIDUALS:
            self.save_res(name, sample, cf, data, design)
        ate.to_csv(f, index=False)
        log(f"end {name} {sample} after {(time.time() - t0) / 60:.1f} min")

    # -- lead placebo ---------------------------------------------------
    def lead(self, sample):
        f = self.out / f"lead_placebo_{sample}.csv"
        if f.exists():
            log(f"skip lead {sample}")
            return
        data = self.data(sample)
        design = self.design(data)
        ate = pd.read_csv(self.out / "scenarios" / f"main_{sample}.csv")
        parts = []
        for t in data.T.columns:                      # one file per treatment, restartable
            g = self.out / "scenarios" / f"lead_{sample}_{t}.part.csv"
            if not g.exists():
                log(f"lead placebo {sample}: {t}")
                r = lead_placebo(data, design, self.a.learner, ate, n_jobs=self.a.n_jobs,
                                 reps=self.a.reps, treatments=[t])
                r.to_csv(g, index=False)
            parts.append(pd.read_csv(g))
        tab = pd.concat(parts, ignore_index=True)
        tab.insert(0, "sample", sample)
        tab = tab.merge(ate[["treatment", "outcome", "p_block"]]
                        .rename(columns={"p_block": "p_main"}), on=["treatment", "outcome"])
        tab.to_csv(f, index=False)
        print(tab.round(4).to_string(index=False), flush=True)

    # -- grid origins (fast learner) ------------------------------------
    def origins(self):
        f = self.out / "block_origins.csv"
        done = pd.read_csv(f) if f.exists() else pd.DataFrame()
        rows = [done] if len(done) else []
        have = set(zip(done["block_km"], done["origin"])) if len(done) else set()
        data = self.data("A")
        todo = [(km, (ox, oy)) for km in (2.0, 3.0, 4.0, 5.0)
                for ox in (0.0, 0.5) for oy in (0.0, 0.5)]
        for km, org in todo:
            lab = f"{org[0]:g}/{org[1]:g}"
            if (km, lab) in have:
                continue
            design = self.design(data, block_km=km, origin=org)
            cf = fit_main(data, design, learner="hgb", n_jobs=self.a.n_jobs,
                          treatments=[IRR], verbose=False)
            ate, _ = effects_table(data, cf, design, wcb_draws=self.a.wcb_draws,
                                   treatments=[IRR], verbose=False)
            ate.insert(0, "origin", lab)
            ate.insert(0, "block_km", km)
            rows.append(ate)
            pd.concat(rows, ignore_index=True).to_csv(f, index=False)
            log(f"origins: {km:g} km, origin {lab}: "
                + ", ".join(f"{o} {th:+.4g}" for o, th in zip(ate["outcome"], ate["theta"])))

    # -- post-estimation ------------------------------------------------
    def post(self):
        f = self.out / "group_contrasts.csv"
        if f.exists():
            log("skip post")
            return
        R = self.a.reps
        con, joint, within, size, rng = [], [], [], [], []
        for sample in self.a.samples:
            cf, data = self.load_res("main", sample)
            block = self.design(data, reps=1).block_id
            season = data.meta["season_year"].values
            raw = data.df_raw
            sdT, sdY = data.T.std(ddof=0), data.Y.std(ddof=0)
            groups = OrderedDict([
                ("weather observed against weather imputed", ~data.imputed["era5"].values),
                ("no covariate imputed against any imputed", ~data.imputed["any"].values),
                ("winter cereals >= 0.5 against other cells",
                 raw["wc_wintercereals"].astype(float).fillna(0).values >= 0.5),
                ("annual crops >= 0.5 against other cells",
                 raw["wc_tempcrops"].astype(float).fillna(0).values >= 0.5),
                ("tree cover < 0.1 against other cells",
                 raw["lc_tree"].astype(float).fillna(0).values < 0.1),
                ("WorldCereal irrigated against not irrigated",
                 raw["wc_irrigation"].astype(float).fillna(0).values >= 0.5)])
            if "elevation" in raw:
                groups["elevation < 100 m against higher"] = raw["elevation"].astype(float).values < 100
            for s in sorted(np.unique(season)):
                groups[f"season {int(s)} against other seasons"] = season == s
            for t in data.T.columns:
                for o in data.Y.columns:
                    pairs = [residual_pair(cf, r, data, t, o) for r in range(R)]
                    for name, m in groups.items():
                        if min(m.sum(), (~m).sum()) < 200:
                            continue
                        g = RB.group_contrast(pairs, m, block)
                        k = sdT[t] / sdY[o]
                        con.append({"sample": sample, "treatment": t, "outcome": o,
                                    "groups": name, **g, "std_in": g["theta_in"] * k,
                                    "std_out": g["theta_out"] * k,
                                    "sd_T_in": float(data.T[t].values[m].std()),
                                    "sd_T_out": float(data.T[t].values[~m].std()),
                                    "sd_Y_in": float(data.Y[o].values[m].std()),
                                    "sd_Y_out": float(data.Y[o].values[~m].std())})
                    w = RB.within_cell(pairs, data.cell_id.values, block)
                    within.append({"sample": sample, "treatment": t, "outcome": o, **w,
                                   "std_within": w["theta_within"] * sdT[t] / sdY[o]})
                    if t == IRR or sample == "B":
                        c = RB.cluster_size_table(pairs, data.coords["longitude"].values,
                                                  data.coords["latitude"].values,
                                                  wcb_draws=self.a.wcb_draws)
                        c.insert(0, "outcome", o); c.insert(0, "treatment", t)
                        size.append(c)
            for o in data.Y.columns:
                joint.append(RB.joint_plr(cf, data, o, R, block))
            r = RB.score_ranges(cf, data, [(t, o) for t in data.T.columns for o in data.Y.columns],
                                season)
            r.insert(0, "sample", sample)
            rng.append(r)
        pd.DataFrame(within).to_csv(self.out / "within_cell.csv", index=False)
        pd.concat(joint).to_csv(self.out / "joint_regression.csv", index=False)
        pd.concat(size).to_csv(self.out / "cluster_length.csv", index=False)
        pd.concat(rng).to_csv(self.out / "residual_ranges_main_learner.csv", index=False)
        pd.DataFrame(con).to_csv(f, index=False)
        log("post-estimation checks written")

    # -- proxy ----------------------------------------------------------
    def proxy(self):
        f = self.out / "irrigation_proxy_auc.csv"
        if f.exists():
            log("skip proxy")
            return
        cf, data = self.load_res("main", "A")
        d = RB.irrigation_character(data, cf, self.a.reps)
        d["deciles"].to_csv(self.out / "irrigation_proxy_deciles.csv", index=False)
        d["correlations"].to_csv(self.out / "irrigation_proxy_correlations.csv", index=False)
        d["persistence"].to_csv(self.out / "irrigation_proxy_persistence.csv", index=False)
        d["radar"].to_csv(self.out / "irrigation_proxy_radar.csv", index=False)
        d["auc"].to_csv(f, index=False)
        print(d["auc"].round(3).to_string(index=False), flush=True)

    # -- where the identifying variation lies ----------------------------
    def variation(self):
        f = self.out / "irrigation_proxy_variation.csv"
        if f.exists():
            log("skip variation")
            return
        cf, data = self.load_res("main", "A")
        block = self.design(data, reps=1).block_id
        q = lambda c: data.df_raw[c].astype(float).fillna(0).values
        V = np.array([cf["res"][(r, ("base", IRR))] for r in range(self.a.reps)])
        U = np.array([cf["res"][(r, ("base", "ndvi_integral"))] for r in range(self.a.reps)])
        agree, con = RB.proxy_variation(
            data.T[IRR].values.astype(float), V, U, data.meta["season_year"].values,
            data.cell_id.values, block, q("wc_irrigation") >= 0.5,
            {"annual crops": q("wc_tempcrops") >= 0.5,
             "winter cereals": q("wc_wintercereals") >= 0.5,
             "tree cover below 0.1": q("lc_tree") < 0.1})
        con.to_csv(self.out / "irrigation_proxy_concentration.csv", index=False)
        agree.to_csv(f, index=False)

    # -- forest ---------------------------------------------------------
    def forest(self):
        f = self.out / "forest" / "calibration.csv"
        if f.exists():
            log("skip forest")
            return
        imp, grp, cal, gates, surf = [], [], [], [], []
        cf, data = self.load_res("main", "A")
        cfn, dn = self.load_res("no_imputed", "A")
        era = set(ERA5_X) | {"miss_weather"}
        full = x_columns_for(data, IRR)
        nocols = x_columns_for(dn, IRR)
        runs = [("all records", cf, data, full, "main"),
                ("all records, no ERA5-Land variables", cf, data,
                 [c for c in full if c not in era], "main"),
                ("records with observed weather", cfn, dn, nocols, "no_imputed")]
        keep = {}
        for label, c, d, cols, name in runs:
            design = self.design(d, name, reps=1)
            X = d.X[cols].values
            for o in d.Y.columns:
                log(f"forest: {label}, {o}")
                u, v = residual_pair(c, 0, d, IRR, o)
                res = H.fit_cate(IRR, o, u, v, X, d.X.index, n_estimators=self.a.cate_trees,
                                 seed=self.a.seed, n_jobs=self.a.n_jobs)
                a, b = RB.forest_importance(res.estimator, cols, d.x_groups)
                for tab, store in ((a, imp), (b, grp)):
                    tab.insert(0, "outcome", o); tab.insert(0, "forest", label)
                    store.append(tab)
                tau = H.crossfit_cate(u, v, X, design.split_sets[0],
                                      n_estimators=self.a.cate_cal_trees, seed=self.a.seed,
                                      n_jobs=self.a.n_jobs)
                blp, g = H.calibration_tests(u, v, tau, design.block_id)
                cal.append({"forest": label, "outcome": o, "n_records": len(u), **blp})
                g.insert(0, "outcome", o); g.insert(0, "forest", label)
                gates.append(g)
                s = pd.DataFrame({"cate": res.cate.values, "cate_cf": tau,
                                  "cell_id": d.cell_id.values,
                                  "season_year": d.meta["season_year"].values,
                                  "longitude": d.coords["longitude"].values,
                                  "latitude": d.coords["latitude"].values,
                                  "weather_imputed": d.imputed["era5"].values,
                                  "winter_cereals": d.df_raw["wc_wintercereals"].values,
                                  "elevation": d.df_raw["elevation"].values
                                  if "elevation" in d.df_raw else np.nan}, index=d.X.index)
                sd = float(np.std(d.T[IRR])) / float(np.std(d.Y[o]))
                s["std_cate"] = s["cate"] * sd
                keep[(label, o)] = s
                (s.groupby("cell_id").agg(longitude=("longitude", "first"),
                                          latitude=("latitude", "first"),
                                          cate=("cate", "mean"), std_cate=("std_cate", "mean"),
                                          cate_cf=("cate_cf", "mean"),
                                          n_seasons=("season_year", "nunique"),
                                          weather_imputed=("weather_imputed", "max"))
                  .reset_index().to_csv(self.out / "forest" /
                                        f"cells_{name}_{'noera5_' if 'no ERA5' in label else ''}{o}.csv",
                                        index=False, float_format="%.6g"))
                # where are the largest conditional estimates?
                q = s["cate"].quantile(0.9)
                for lab, m in (("weather observed", ~s["weather_imputed"]),
                               ("weather imputed", s["weather_imputed"]),
                               ("elevation < 100 m", s["elevation"] < 100),
                               ("elevation >= 100 m", s["elevation"] >= 100)):
                    if m.sum():
                        surf.append({"forest": label, "outcome": o, "records": lab,
                                     "n": int(m.sum()), "mean_cate": float(s.loc[m, "cate"].mean()),
                                     "mean_std_cate": float(s.loc[m, "std_cate"].mean()),
                                     "share_in_top_decile": float((s.loc[m, "cate"] >= q).mean())})
        agree = []
        for o in data.Y.columns:
            ref = keep[("all records", o)]
            for label in ("all records, no ERA5-Land variables", "records with observed weather"):
                oth = keep[(label, o)]
                idx = ref.index.intersection(oth.index)
                agree.append({"outcome": o, "compared_with": label, "n": len(idx),
                              "spearman_cate": ref.loc[idx, "cate"].corr(oth.loc[idx, "cate"], method="spearman"),
                              "spearman_out_of_fold": ref.loc[idx, "cate_cf"].corr(
                                  oth.loc[idx, "cate_cf"], method="spearman")})
        d = self.out / "forest"
        pd.concat(imp).to_csv(d / "importance_covariates.csv", index=False)
        pd.concat(grp).to_csv(d / "importance_groups.csv", index=False)
        pd.concat(gates).to_csv(d / "gates.csv", index=False)
        pd.DataFrame(surf).to_csv(d / "surface_by_group.csv", index=False)
        pd.DataFrame(agree).to_csv(d / "surface_agreement.csv", index=False)
        pd.DataFrame(cal).to_csv(f, index=False)
        log("forest checks written")

    # -- layers for the maps --------------------------------------------
    def layers(self):
        f = self.out / "map_layers.csv.gz"
        if f.exists():
            log("skip layers")
            return
        from dml.sample import make_cell_id
        data = self.data("A")
        cid = make_cell_id(self.df)
        cols = [c for c in ("longitude", "latitude", "pixel_x", "pixel_y", "elevation",
                            "lc_water", "lc_crop", "lc_tree", "wc_tempcrops",
                            "wc_wintercereals", "wc_irrigation") if c in self.df]
        L = self.df[cols].groupby(cid.values).first()
        T = data.T.assign(weather_imputed=data.imputed["era5"].astype(float), records=1.0)
        g = T.groupby(cid.loc[T.index].values)
        M = g.mean().drop(columns="records")
        M["records"] = g["records"].sum()
        L = L.join(M)
        L.to_csv(f, index_label="cell", float_format="%.6g")
        # analysis sample, so that later questions need no further run here
        for sample in self.a.samples:
            d = self.data(sample)
            lead = d.leads.reset_index(drop=True)
            tab = pd.concat([d.meta.reset_index(drop=True), d.coords.reset_index(drop=True),
                             d.cell_id.rename("cell_id").reset_index(drop=True),
                             d.T.reset_index(drop=True), d.Y.reset_index(drop=True), lead,
                             d.imputed.add_prefix("imputed_").astype(int).reset_index(drop=True),
                             d.df_raw[[c for c in d.X.columns if c in d.df_raw]]
                             .reset_index(drop=True),
                             d.df_raw[[c for c in ("wc_irrigation", "vhvv_summer", "s1v_summer",
                                                   "s1w2_summer", "s1w3_summer", "s1v_early",
                                                   "s1w2_early", "s1w3_early")
                                       if c in d.df_raw]].reset_index(drop=True)], axis=1)
            tab.to_csv(self.out / f"analysis_sample_{sample}.csv.gz", index=False,
                       float_format="%.5g")
        log("map layers and analysis samples written")


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def _md(df, digits=3):
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda x: "" if pd.isna(x) else f"{x:.{digits}g}")
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    rule = "|" + "---|" * len(d.columns)
    body = ["| " + " | ".join(map(str, r)) + " |" for r in d.values.tolist()]
    return "\n".join([head, rule, *body])


def summary(out):
    out = Path(out)
    L = ["# Robustness results", "",
         "theta in units of the outcome per unit of the proxy; std = SD of the outcome per "
         "SD of the proxy; 95% intervals from block-clustered standard errors.", ""]
    files = sorted((out / "scenarios").glob("*_[AB].csv"))
    if files:
        s = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        s.to_csv(out / "scenarios_all.csv", index=False)
        order = {n: i for i, n in enumerate(SCENARIOS)}
        s["o"] = s["scenario"].map(order)
        s = s.sort_values(["treatment", "outcome", "o"])
        cols = ["scenario", "n_records", "G_block", "theta", "ci_low", "ci_high", "p_block",
                "p_wild_cluster", "std_effect_per_sd"]
        for (t, o), g in s.groupby(["treatment", "outcome"]):
            L += [f"## {t} and {o}", "", _md(g[cols]), ""]

    def add(title, name, cols=None, query=None):
        f = out / name
        if f.exists():
            d = pd.read_csv(f)
            if query:
                d = d.query(query)
            L.extend([f"## {title}", "", _md(d[cols] if cols else d), ""])
    for smp in "AB":
        add(f"Future-treatment placebo, main learner, sample {smp}", f"lead_placebo_{smp}.csv",
            ["treatment", "outcome", "theta_main", "p_main", "theta_lead", "ci_low", "ci_high", "p",
             "ratio_lead_main", "n_reps", "share_pass", "consistent"])
    add("Block side and grid origin (fast learner)", "block_origins.csv",
        ["block_km", "origin", "outcome", "G_block", "theta", "ci_low", "ci_high",
         "std_effect_per_sd"])
    add("Groups of records (irrigation proxy)", "group_contrasts.csv",
        ["outcome", "groups", "n_in", "n_out", "theta_in", "ci_low_in", "ci_high_in", "theta_out",
         "ci_low_out", "ci_high_out", "theta_diff", "p_diff"], "treatment == 'irrigation_proxy'")
    add("All proxies in one regression", "joint_regression.csv")
    add("Within and between cells", "within_cell.csv",
        ["treatment", "outcome", "theta_within", "ci_low_within", "ci_high_within", "p_within",
         "theta_between", "ci_low_between", "ci_high_between", "p_between", "std_within",
         "within_share_of_residual_variance"])
    add("Assumed dependence length (irrigation proxy)", "cluster_length.csv",
        None, "treatment == 'irrigation_proxy'")
    add("Autocorrelation ranges, main learner", "residual_ranges_main_learner.csv")
    add("Irrigation proxy against WorldCereal", "irrigation_proxy_auc.csv")
    add("Irrigation proxy: residual, its magnitude and WorldCereal", "irrigation_proxy_variation.csv")
    add("Irrigation proxy: concentration of the variation", "irrigation_proxy_concentration.csv")
    add("Irrigation proxy: persistence", "irrigation_proxy_persistence.csv")
    add("Irrigation proxy: radar wetting", "irrigation_proxy_radar.csv")
    add("Irrigation proxy: deciles", "irrigation_proxy_deciles.csv")
    add("Forest split drivers by group", "forest/importance_groups.csv")
    add("Forest split drivers, 15 leading covariates", "forest/importance_covariates.csv",
        ["forest", "outcome", "rank", "covariate", "group", "importance"], "rank <= 15")
    add("Forest calibration", "forest/calibration.csv")
    add("Forest surfaces by group", "forest/surface_by_group.csv")
    add("Forest surfaces: agreement", "forest/surface_agreement.csv")
    (out / "ROBUSTNESS.md").write_text("\n".join(L), encoding="utf-8")
    log(f"summary written: {out / 'ROBUSTNESS.md'}")


def manifest(a, out):
    import hashlib
    import platform
    h = hashlib.sha256()
    with open(a.input, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    ver = {}
    for m in ("numpy", "pandas", "sklearn", "scipy", "econml", "catboost", "joblib"):
        try:
            ver[m] = __import__(m).__version__
        except Exception:
            ver[m] = None
    (Path(out) / "run_manifest.json").write_text(json.dumps(
        {"written": stamp(), "args": vars(a), "input_sha256": h.hexdigest(),
         "python": platform.python_version(), "cpu_count": os.cpu_count(), "versions": ver,
         "outcome_period_covariates": OUTCOME_PERIOD_X, "era5_land_covariates": ERA5_X,
         "scenarios": {k: LABELS[k] for k in SCENARIOS}}, indent=2, default=str))


def pack(out):
    """
    Two archives next to the output folder: <out>_results.zip (tables, forest
    surfaces, map layers) and <out>_data.zip (analysis samples and residuals).
    """
    import zipfile
    out = Path(out)
    res, dat = [], []
    for f in sorted(out.rglob("*")):
        if f.is_file():
            (dat if f.parent.name == "residuals" or f.name.startswith("analysis_sample")
             else res).append(f)
    for tag, files in (("results", res), ("data", dat)):
        z = out.parent / f"{out.name}_{tag}.zip"
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as h:
            for f in files:
                h.write(f, f.relative_to(out.parent))
        log(f"packed {len(files)} files: {z} ({z.stat().st_size / 1e6:.1f} MB)")


STAGES = ["main", "lead", "no_imputed", "block4", "controls", "outcome_period", "combined",
          "cereals", "post", "proxy", "variation", "forest", "layers", "block5", "block3",
          "no_imputed_any", "worldcover", "origins"]


def main(argv=None):
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--input", "-i", required=True)
    p.add_argument("--output-dir", "-o", required=True)
    p.add_argument("--learner", default="stacking4h", choices=list(LEARNERS))
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--block-km", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--wcb-draws", type=int, default=1999)
    p.add_argument("--cate-trees", type=int, default=500)
    p.add_argument("--cate-cal-trees", type=int, default=200)
    p.add_argument("--samples", default="AB", choices=["A", "B", "AB"])
    p.add_argument("--stages", nargs="*", default=STAGES, choices=STAGES)
    p.add_argument("--all-treatments", dest="irrigation_only_where_sufficient",
                   action="store_false",
                   help="Estimate all five treatments in every scenario.")
    a = p.parse_args(argv)
    t0 = time.time()
    run = Run(a)
    manifest(a, a.output_dir)
    log(f"{os.cpu_count()} logical cores; learner {a.learner}, {a.reps} partitions; "
        f"stages: {', '.join(a.stages)}")
    failed = []
    for st in STAGES:
        if st not in a.stages:
            continue
        try:
            if st in SCENARIOS:
                for smp in SCENARIOS[st][3]:
                    if smp in a.samples:
                        run.scenario(st, smp)
            elif st == "lead":
                for smp in a.samples:
                    run.lead(smp)
            else:
                getattr(run, st)()
        except Exception:
            failed.append(st)
            log(f"stage {st} FAILED, continuing with the next stage")
            traceback.print_exc()
        try:
            summary(a.output_dir)
        except Exception:
            traceback.print_exc()
    pack(a.output_dir)
    log(f"finished in {(time.time() - t0) / 60:.1f} min"
        + (f"; FAILED stages: {', '.join(failed)}" if failed else "; all stages completed"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
