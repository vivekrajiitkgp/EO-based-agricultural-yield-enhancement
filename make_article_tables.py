"""
make_article_tables.py
----------------------
LaTeX tables of the robustness analyses: table 6 of the article and
supplementary tables S11 to S14, written from the output files, so that no
number is typed by hand.

    python make_article_tables.py \\
        --robustness dml_outputs_paphos_100m_v2_robustness \\
        --output-dir tables_article

Supplementary files hold one complete table environment each (packages booktabs,
tabularx and pdflscape); table 6 holds the tabular only.
The proxy-variation part of table S14 is computed from the residuals and the
analysis sample when run_robustness.py has not written it.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

IRR = "irrigation_proxy"
T = {"irrigation_proxy": "Irrigation", "sowing_onset": "Sowing onset",
     "cover_crop_proxy": "Cover crop", "fertilisation_proxy": "Fertilisation",
     "rotation_proxy": "Rotation"}
O = {"peak_evi": "Peak EVI", "ndvi_integral": "NDVI integral",
     "ndvi_integral_may": "NDVI integral to 31 May", "greenup_rate": "Green-up rate"}


def num(x, sig=3):
    """Three significant digits, scientific below 0.001, LaTeX minus."""
    if x is None or not np.isfinite(x):
        return "--"
    if x == 0:
        return "0"
    e = int(np.floor(np.log10(abs(x))))
    if e < -3:
        m = f"{x / 10 ** e:.{sig - 1}f}"
        return rf"${m}\times10^{{{e}}}$"
    s = f"{x:.{max(sig - 1 - int(np.floor(np.log10(abs(float(f'{x:.{sig}g}'))))), 0)}f}"
    return f"${s}$" if s.startswith("-") else s


def fix(x, d):
    s = f"{x:.{d}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return f"${s}$" if s.startswith("-") else s


def ci(lo, hi, d=None):
    f = (lambda v: num(v)) if d is None else (lambda v: fix(v, d))
    return f"{f(lo)} to {f(hi)}"


def pval(p):
    return "$<0.001$" if p < 0.001 else f"{p:.3f}" if p < 0.0995 else f"{p:.2f}"


def thousands(n):
    return f"{int(n):,}"


class Tables:
    def __init__(self, rob, out):
        self.d, self.out = Path(rob), Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        files = sorted((self.d / "scenarios").glob("*_[AB].csv"))
        self.s = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

    def get(self, sc, t, o):
        r = self.s[(self.s["scenario"] == sc) & (self.s["treatment"] == t) & (self.s["outcome"] == o)]
        return r.iloc[0] if len(r) else None

    def write(self, name, lines):
        (self.out / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("written", self.out / name)

    # ------------------------------------------------------------- table 6
    def table6(self):
        rows = [("main", r"Reference (table~\ref{tab:ate})"),
                ("no_imputed", "Observed ERA5-Land variables only"),
                ("no_imputed_any", "No imputed covariate"),
                ("block3", r"3\,km blocks"), ("block4", r"4\,km blocks"), ("block5", r"5\,km blocks"),
                ("controls", "Other four proxies controlled"),
                ("outcome_period", "No covariate from the outcome period"),
                ("worldcover", "Cropland from WorldCover 2020 only"),
                ("cereals", "Winter-cereal cells"),
                ("combined", r"Combined: observed ERA5-Land variables, 4\,km blocks, other proxies "
                             "controlled, no covariate from the outcome period")]
        L = [r"\begin{tabularx}{\textwidth}{@{}Lrrr@{\ }lcr@{\ }lc@{}}", r"\toprule",
             r" & & & \multicolumn{3}{c}{Integral to 30 June} & \multicolumn{3}{c}{Integral to 31 May} \\",
             r"\cmidrule(lr){4-6}\cmidrule(l){7-9}",
             r"Analysis & Records & $G$ & \multicolumn{2}{c}{$\theta$ (95\% CI)} & SD/SD & "
             r"\multicolumn{2}{c}{$\theta$ (95\% CI)} & SD/SD \\", r"\midrule"]
        for sc, lab in rows:
            a, b = self.get(sc, IRR, "ndvi_integral"), self.get(sc, IRR, "ndvi_integral_may")
            c = [f"{fix(x['theta'], 1)} & ({ci(x['ci_low'], x['ci_high'], 1)}) & "
                 f"{fix(x['std_effect_per_sd'], 2)}" for x in (a, b)]
            L.append(f"{lab} & {thousands(a['n_records'])} & {int(a['G_block'])} & {c[0]} & {c[1]} \\\\")
        L += [r"\bottomrule", r"\end{tabularx}"]
        self.write("table6_robustness.tex", L)

    # ------------------------------------------------------------- S11
    def s11(self):
        cols = [("main", "Reference"), ("no_imputed", "Observed weather"),
                ("block4", r"4\,km blocks"), ("block5", r"5\,km blocks")]
        L = [r"\begin{landscape}\begin{table}\centering\scriptsize",
             r"\caption{All pairs under the main robustness analyses, in SD of the outcome per SD of the proxy "
             r"with block-clustered 95\% intervals (stacking ensemble, ten partitions). Observed weather: records "
             r"whose ERA5-Land variables are observed. $n$: records; $G$: blocks. * marks an interval excluding "
             r"zero. The NDVI integral to 31 May uses the same records as the integral to 30 June.}"
             r"\label{tab:S11}", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{@{}ll" + "r@{\\ }l" * len(cols) + r"@{}}\toprule",
             "Proxy & Outcome & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{c[1]}}}" for c in cols) + r"\\"]
        for smp, o in (("Peak EVI, integrals", "ndvi_integral"), ("Green-up rate", "greenup_rate")):
            L.append(f" & {smp}: $n$, $G$ & " + " & ".join(
                rf"\multicolumn{{2}}{{c}}{{{thousands(self.get(c, IRR, o)['n_records'])}, "
                rf"{int(self.get(c, IRR, o)['G_block'])}}}" for c, _ in cols) + r"\\")
        L.append(r"\midrule")
        for t in T:
            for i, o in enumerate(O):
                cells = []
                for c, _ in cols:
                    r = self.get(c, t, o)
                    k = r["std_effect_per_sd"] / r["theta"]
                    star = "*" if r["ci_low"] * r["ci_high"] > 0 else ""
                    cells.append(f"{fix(r['std_effect_per_sd'], 3)}{star} & "
                                 f"({ci(r['ci_low'] * k, r['ci_high'] * k, 3)})")
                L.append(f"{T[t] if i == 0 else ''} & {O[o]} & " + " & ".join(cells) + r"\\")
            L.append(r"\addlinespace[2pt]")
        L[-1] = r"\bottomrule\end{tabular}\end{table}\end{landscape}"
        self.write("tableS11_all_pairs.tex", L)

    # ------------------------------------------------------------- S12
    def s12(self):
        g = pd.read_csv(self.d / "group_contrasts.csv")
        names = [("weather observed against weather imputed", "weather observed", "imputed"),
                 ("winter cereals >= 0.5 against other cells", "winter cereals", "other cells"),
                 ("annual crops >= 0.5 against other cells", "annual crops", "other cells"),
                 ("tree cover < 0.1 against other cells", "tree cover below 0.1", "other cells"),
                 ("WorldCereal irrigated against not irrigated", "mapped as irrigated", "other cells"),
                 ("elevation < 100 m against higher", r"elevation below 100\,m", "higher"),
                 ("season 2020 against other seasons", "season 2020/21", "other seasons"),
                 ("season 2021 against other seasons", "season 2021/22", "other seasons"),
                 ("season 2022 against other seasons", "season 2022/23", "other seasons")]
        L = [r"\begin{table}[p]\centering\scriptsize",
             r"\caption{(a) The irrigation proxy and the NDVI integral in groups of records, from the residuals of "
             r"the main fit: $\theta$ in NDVI$\cdot$days per unit of the proxy in each group and the difference "
             r"between the groups, with 95\% intervals clustered by 2\,km block. (b) All pairs, in SD of the outcome "
             r"per SD of the proxy: joint, all five proxies in one regression of residuals that share the base "
             r"adjustment set; within, residuals demeaned within cells, so that only changes between seasons "
             r"contribute; between, cell means of the residuals. The fertilisation proxy is adjusted for January to "
             r"February NDVI in the within and between columns but not in the joint column.}\label{tab:S12}",
             r"\setlength{\tabcolsep}{2.5pt}",
             r"\begin{tabular}{@{}llrrr@{\ }lr@{\ }lr@{\ }lr@{}}\toprule (a) Group & Against & \multicolumn{2}{c}{Records} & "
             r"\multicolumn{2}{c}{$\theta$, group} & \multicolumn{2}{c}{$\theta$, other} & "
             r"\multicolumn{2}{c}{Difference} & $p$\\\midrule"]
        for o in ("ndvi_integral", "ndvi_integral_may"):
            L.append(rf"\multicolumn{{11}}{{@{{}}l}}{{\textit{{{O[o] + (' to 30 June' if o == 'ndvi_integral' else '')}}}}}\\")
            for key, a, b in names:
                r = g[(g["treatment"] == IRR) & (g["outcome"] == o) & (g["groups"] == key)].iloc[0]
                L.append(f"{a} & {b} & {thousands(r['n_in'])} & {thousands(r['n_out'])} & " + " & ".join(
                    f"{fix(r['theta_' + k], 1)} & ({ci(r['ci_low_' + k], r['ci_high_' + k], 1)})"
                    for k in ("in", "out", "diff")) + f" & {pval(r['p_diff'])}\\\\")
        L.append(r"\bottomrule\end{tabular}\\[8pt]")
        j = pd.read_csv(self.d / "joint_regression.csv").set_index(["treatment", "outcome"])
        w = pd.read_csv(self.d / "within_cell.csv").set_index(["treatment", "outcome"])
        L.append(r"\resizebox{\textwidth}{!}{\begin{tabular}{@{}llr@{\ }lr@{\ }lr@{\ }l@{}}\toprule (b) Proxy & Outcome & \multicolumn{2}{c}{Joint} & "
                 r"\multicolumn{2}{c}{Within cells} & \multicolumn{2}{c}{Between cells}\\\midrule")
        for t in T:
            for i, o in enumerate(O):
                m = self.get("main", t, o)
                k = m["std_effect_per_sd"] / m["theta"]
                a, b = j.loc[(t, o)], w.loc[(t, o)]
                trip = [(a["theta"], a["ci_low"], a["ci_high"]),
                        (b["theta_within"], b["ci_low_within"], b["ci_high_within"]),
                        (b["theta_between"], b["ci_low_between"], b["ci_high_between"])]
                L.append(f"{T[t] if i == 0 else ''} & {O[o]} & " + " & ".join(
                    f"{fix(x * k, 3)}{'*' if l * h > 0 else ''} & ({ci(l * k, h * k, 3)})"
                    for x, l, h in trip) + r"\\")
        L.append(r"\bottomrule\end{tabular}}\end{table}")
        self.write("tableS12_groups_joint_within.tex", L)

    # ------------------------------------------------------------- S13
    def s13(self):
        c = pd.read_csv(self.d / "cluster_length.csv")
        c = c[c["treatment"] == IRR]
        L = [r"\begin{table}[p]\centering\scriptsize",
             r"\caption{Spatial dependence, irrigation proxy and NDVI integral. (a) Standard errors that allow longer "
             r"dependence, from the residuals of the main fit: clusters are blocks of the given side; Conley, spatial "
             r"heteroskedasticity- and autocorrelation-consistent errors with a Bartlett kernel and the given cutoff. "
             r"With 12 clusters the wild cluster bootstrap has little power. (b) Refits with other block sides and four "
             r"origins of the block grid each, shifted by half a block in either direction (gradient boosting, ten "
             r"partitions). (c) Practical autocorrelation range of the cross-fitted residuals of the main learner and "
             r"of the score $(\tilde Y-\hat\theta\tilde T)\tilde T$ that enters the variance; $<0.05$, no "
             r"dependence detectable between neighbouring cells.}\label{tab:S13}",
             r"\setlength{\tabcolsep}{2.5pt}",
             r"\begin{tabular}{@{}lrrrcrrcr@{}}\toprule (a) & Length & & \multicolumn{3}{c}{Integral to 30 June} & "
             r"\multicolumn{3}{c}{Integral to 31 May}\\\cmidrule(lr){4-6}\cmidrule(l){7-9}"
             r"Method & (km) & $G$ & SE & 95\% CI & $p$, wild & SE & 95\% CI & $p$, wild\\\midrule"]
        a = c[c["outcome"] == "ndvi_integral"].reset_index(drop=True)
        b = c[c["outcome"] == "ndvi_integral_may"].reset_index(drop=True)
        for x, y in zip(a.to_dict("records"), b.to_dict("records")):
            cl = x["method"] == "block clusters"
            L.append(f"{'Block clusters' if cl else 'Conley'} & {x['length_km']:g} & {int(x['G']) if cl else '--'} & "
                     + " & ".join(f"{fix(z['se_block'], 2)} & {ci(z['ci_low'], z['ci_high'], 1)} & "
                                  f"{pval(z['p_wild_cluster']) if cl else '--'}" for z in (x, y)) + r"\\")
        L.append(r"\bottomrule\end{tabular}\\[8pt]")
        o = pd.read_csv(self.d / "block_origins.csv")
        L.append(r"\begin{tabular}{@{}rrrcrc@{}}\toprule (b) Block side (km) & $G$ & \multicolumn{2}{c}{Integral to 30 June} & "
                 r"\multicolumn{2}{c}{Integral to 31 May}\\\cmidrule(lr){3-4}\cmidrule(l){5-6}"
                 r" & & $\theta$, range & widest 95\% limits & $\theta$, range & widest 95\% limits\\\midrule")
        for km, h in o.groupby("block_km"):
            q = [h[h["outcome"] == k] for k in ("ndvi_integral", "ndvi_integral_may")]
            L.append(f"{km:g} & {h['G_block'].min()} to {h['G_block'].max()} & " + " & ".join(
                f"{fix(z['theta'].min(), 1)} to {fix(z['theta'].max(), 1)} & "
                f"{ci(z['ci_low'].min(), z['ci_high'].max(), 1)}" for z in q) + r"\\")
        L.append(r"\bottomrule\end{tabular}\\[8pt]")
        r = pd.read_csv(self.d / "residual_ranges_main_learner.csv").set_index(["treatment", "outcome", "series"])["range_km"]
        outs = list(O)
        rng = lambda x: "$<0.05$" if x < 0.05 else fix(x, 2)
        L.append(r"\begin{tabular}{@{}lrrrrr@{}}\toprule (c) Range (km) & Residual of the proxy & \multicolumn{4}{c}{Score, by outcome}"
                 r"\\\cmidrule(l){3-6} & & " + " & ".join(O[k] for k in outs) + r"\\\midrule")
        for t in T:
            L.append(f"{T[t]} & {rng(max(r[(t, k, 'treatment residual')] for k in outs))} & "
                     + " & ".join(rng(r[(t, k, "score")]) for k in outs) + r"\\")
        L.append(r"\midrule Residual of the outcome & & " + " & ".join(
            rng(max(r[(t, k, "outcome residual")] for t in T)) for k in outs) + r"\\")
        L.append(r"\bottomrule\end{tabular}\end{table}")
        self.write("tableS13_dependence.tex", L)

    # ------------------------------------------------------------- S14
    def variation(self):
        f, h = self.d / "irrigation_proxy_variation.csv", self.d / "irrigation_proxy_concentration.csv"
        if f.exists() and h.exists():
            return pd.read_csv(f), pd.read_csv(h)
        from dml.robustness import proxy_variation
        a = pd.read_csv(self.d / "analysis_sample_A.csv.gz")
        z = np.load(self.d / "residuals" / "main_A.npz")
        if len(a) != len(z["block_id"]):
            raise RuntimeError("analysis sample and residuals do not match")
        reps = sorted({int(k.split("|")[0]) for k in z.files if "|" in k})
        V = np.array([z[f"{r}|base|{IRR}"] for r in reps], float)
        U = np.array([z[f"{r}|base|ndvi_integral"] for r in reps], float)
        q = lambda c: a[c].astype(float).fillna(0).values
        x, y = proxy_variation(a[IRR].values.astype(float), V, U, a["season_year"].values,
                               a["cell_id"].values, z["block_id"], q("wc_irrigation") >= 0.5,
                               {"annual crops": q("wc_tempcrops") >= 0.5,
                                "winter cereals": q("wc_wintercereals") >= 0.5,
                                "tree cover below 0.1": q("lc_tree") < 0.1})
        x.to_csv(self.out / f.name, index=False)
        y.to_csv(self.out / h.name, index=False)
        return x, y

    def s14(self):
        v, con = self.variation()
        c = con.set_index("quantity")["value"]
        L = [r"\begin{table}[p]\centering\scriptsize",
             r"\caption{What the irrigation proxy measures and what drives the forest. (a) AUC against cells with a "
             r"WorldCereal 2021 active-irrigation fraction of at least 0.5, with 95\% intervals from a block bootstrap: "
             r"the proxy, its cross-fitted residual (median of ten partitions) and the magnitude of that residual. "
             rf"The SD of the proxy between the three seasons of a cell gives an AUC of {fix(c['auc_between_season_sd'], 2)} "
             rf"({ci(c['auc_between_season_sd_low'], c['auc_between_season_sd_high'], 2)}); it averages "
             rf"{fix(c['mean_between_season_sd_reference'], 3)} on mapped irrigated cells and "
             rf"{fix(c['mean_between_season_sd_other'], 3)} on the others. (b) Radar wetting events. (c) Causal forests for "
             r"the irrigation proxy and the NDVI integral: importance is the share of the heterogeneity created by the "
             r"splits, weighted by depth; Q5$-$Q1 is the difference between the top and bottom quintile of the "
             r"out-of-fold prediction, in NDVI$\cdot$days per unit; rank correlations are with the forest on all "
             r"records, refitted here, so that its values differ slightly from table~S9.}\label{tab:S14}", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{@{}llrr@{\ }lr@{\ }lr@{\ }l@{}}\toprule (a) Cells & Season & $n$ irrigated / all & "
             r"\multicolumn{2}{c}{Proxy} & \multicolumn{2}{c}{Residual} & \multicolumn{2}{c}{$|$Residual$|$}\\\midrule"]
        for r in v.to_dict("records"):
            sea = str(r["season"])
            sea = "all" if sea == "all" else f"{sea}/{(int(float(sea)) + 1) % 100}"
            L.append(f"{r['subset']} & {sea} & {r['n_reference']} / {thousands(r['n'])} & " + " & ".join(
                f"{fix(r['auc_' + k], 2)} & ({ci(r['auc_' + k + '_low'], r['auc_' + k + '_high'], 2)})"
                for k in ("raw", "residual", "abs_residual")) + r"\\")
        L.append(r"\bottomrule\end{tabular}\\[8pt]")
        d = pd.read_csv(self.d / "irrigation_proxy_radar.csv")
        L.append(r"\begin{tabular}{@{}lrrrr@{}}\toprule (b) Season & \multicolumn{2}{c}{Usable image pairs, median} & "
                 r"\multicolumn{2}{c}{Pairs with a VV rise of}\\\cmidrule(lr){2-3}\cmidrule(l){4-5}"
                 r" & 1 Jul to 30 Sep & 1 Oct to 14 Feb & $\ge2$\,dB (\%) & $\ge3$\,dB (\%)\\\midrule")
        for r in d.to_dict("records"):
            L.append(f"{int(r['season'])}/{(int(r['season']) + 1) % 100} & {r['valid_pairs_summer_median']:.0f} & "
                     f"{r['valid_pairs_early_median']:.0f} & {100 * r['mean_wetting_share_2dB']:.1f} & "
                     f"{100 * r['mean_wetting_share_3dB']:.2f}\\\\")
        L.append(r"\bottomrule\end{tabular}\\[8pt]")
        q = self.d / "forest"
        o = "ndvi_integral"
        fr = [("all records", "All records"),
              ("all records, no ERA5-Land variables", "All records, no ERA5-Land variables"),
              ("records with observed weather", "Observed ERA5-Land variables only")]
        G = pd.read_csv(q / "importance_groups.csv").query("outcome == @o").set_index(["forest", "group"])["importance"]
        I = pd.read_csv(q / "importance_covariates.csv").query("outcome == @o")
        C = pd.read_csv(q / "calibration.csv").query("outcome == @o").set_index("forest")
        S = pd.read_csv(q / "surface_agreement.csv").query("outcome == @o").set_index("compared_with")["spearman_cate"]
        M = pd.read_csv(q / "surface_by_group.csv").query("outcome == @o")
        L.append(r"\begin{tabularx}{\textwidth}{@{}L" + "r" * len(fr) + r"@{}}\toprule (c) Forest & "
                 + " & ".join(rf"\parbox[t]{{2.6cm}}{{\raggedleft {n}}}" for _, n in fr) + r"\\\midrule")
        L.append("Records & " + " & ".join(thousands(C.loc[f, "n_records"]) for f, _ in fr) + r"\\")
        grp = [("phenology_pre_season", "Pre-season phenology"), ("soil", "Soil"), ("weather", "Weather"),
               ("measurement", "Counts of clear observations"), ("land_cover", "Land cover"),
               ("terrain", "Terrain"), ("missing_indicators", "Missingness indicators"), ("season", "Season")]
        era = "tmean_early tmean_late tmax_late gdd_early gdd_late pet_early pet_late cwb_early cwb_late swvl1_sep".split()
        for k, n in grp:
            L.append(f"Importance (\\%): {n.lower()} & " + " & ".join(
                f"{100 * G.get((f, k), np.nan):.1f}" for f, _ in fr) + r"\\")
            if k == "weather":
                L.append(r"\quad of which ERA5-Land variables & " + " & ".join(
                    f"{100 * I[(I['forest'] == f) & I['covariate'].isin(era)]['importance'].sum():.1f}"
                    for f, _ in fr) + r"\\")
        nm = {"cec": "cation exchange capacity", "soc": "soil organic carbon", "pre_NDVI_c0": "mean pre-season NDVI",
              "n_early": "clear images, early season", "pre_VV_c0": "mean pre-season VV",
              "cwb_late": "water balance, 15 Feb to 30 Jun", "cwb_early": "water balance, 1 Oct to 14 Feb",
              "pre_VH_sin2": "VH, semi-annual sine", "pre_VV_VH_ratio_sin2": "VV minus VH, semi-annual sine",
              "pre_VH_cos1": "VH, annual cosine", "lc_grass": "grassland fraction"}
        for k in range(1, 6):
            L.append(f"Covariate ranked {k} & " + " & ".join(
                (lambda r: rf"\parbox[t]{{3.6cm}}{{\raggedleft {nm.get(r['covariate'], r['covariate'].replace('_', ' '))} ({100 * r['importance']:.1f})}}")(
                    I[(I["forest"] == f) & (I["rank"] == k)].iloc[0]) for f, _ in fr) + r"\\")
        mean = {}
        for f, _ in fr:
            z = M[(M["forest"] == f) & M["records"].isin(["weather observed", "weather imputed"])]
            mean[f] = float((z["mean_cate"] * z["n"]).sum() / z["n"].sum())
        L.append("Mean of the surface & " + " & ".join(fix(mean[f], 1) for f, _ in fr) + r"\\")
        L.append("Calibration slope ($p$) & " + " & ".join(
            f"{fix(C.loc[f, 'beta_differential'], 2)} ({pval(C.loc[f, 'beta_p_one_sided'])})" for f, _ in fr) + r"\\")
        L.append("Q5$-$Q1 ($p$) & " + " & ".join(
            f"{fix(C.loc[f, 'gates_top_minus_bottom'], 1)} ({pval(C.loc[f, 'gates_top_minus_bottom_p'])})" for f, _ in fr) + r"\\")
        L.append("Rank correlation of the surfaces & 1 & " + " & ".join(fix(S[f], 2) for f, _ in fr[1:]) + r"\\")
        L.append(r"\bottomrule\end{tabularx}\end{table}")
        self.write("tableS14_proxy_forest.tex", L)


def main():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--robustness", required=True)
    p.add_argument("--output-dir", default="tables_article")
    a = p.parse_args()
    t = Tables(a.robustness, a.output_dir)
    t.table6(); t.s11(); t.s12(); t.s13(); t.s14()


if __name__ == "__main__":
    main()
