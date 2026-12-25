"""
make_article_figures.py
-----------------------
Map figures of the article (figures 2 and 4, supplementary figures S2 and S3)
with terrain contours and place labels, and the forest plot (figure 3). Matplotlib, SciPy and Pillow only.

    python make_article_figures.py \\
        --main dml_outputs_paphos_100m_v2 \\
        --greenup dml_outputs_paphos_100m_v2_greenup \\
        --robustness dml_outputs_paphos_100m_v2_robustness \\
        --output-dir figures_article

Terrain and the coastline come from map_layers.csv.gz (elevation and grid
cells of the exported table), proxies and conditional estimates from the
GeoTIFFs of the main runs, and the forest on records with observed weather
from the robustness run. The colour convention is that of the submitted
article: sea light blue, land without an estimate grey, 2nd to 98th
percentile, conditional maps centred on zero.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, Normalize, TwoSlopeNorm
from matplotlib.patches import Rectangle
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

SEA, LAND, CONTOUR = "#9ecae1", "#d9d9d9", "#5b4a3a"
EXTENT = (32.3847, 32.6520, 34.6803, 34.8505)        # lon0, lon1, lat0, lat1
CONTOURS = (100, 200, 300, 400, 500, 600)
# Paphos: city centre; Kouklia: NGA GEOnet Names Server (34.7097 N, 32.5748 E)
PLACES = [("Paphos", 32.4180, 34.7670, "left"), ("Kouklia", 32.5748, 34.7097, "left")]
REGIONS = [("southern\ncoastal plain", 32.5030, 34.6995),
           ("eastern\nhinterland", 32.6180, 34.8080)]
MM = 1 / 25.4
ASSETS = Path(__file__).resolve().parent / "docs" / "figure_assets"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.5, "axes.linewidth": 0.5,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2.2, "ytick.major.size": 2.2,
                     "contour.linewidth": 0.35, "pdf.fonttype": 42})


def read_tif(path):
    im = Image.open(path)
    a = np.array(im, float)
    sx, sy = im.tag_v2[33550][:2]
    x0, y0 = im.tag_v2[33922][3:5]
    ny, nx = a.shape
    return a, (x0, x0 + nx * sx, y0 - ny * sy, y0)


class Terrain:
    """Elevation and land mask on a regular lon-lat grid."""

    def __init__(self, layers, step=0.0010):
        d = pd.read_csv(layers)
        lon0, lon1, lat0, lat1 = EXTENT
        self.lon = np.arange(lon0, lon1, step)
        self.lat = np.arange(lat0, lat1, step)
        gx, gy = np.meshgrid(self.lon, self.lat)
        k = np.cos(np.radians(d["latitude"].mean()))
        tree = cKDTree(np.column_stack([d["longitude"] * k, d["latitude"]]))
        dist, idx = tree.query(np.column_stack([gx.ravel() * k, gy.ravel()]), k=1)
        land = (dist < 0.00085) & (d["lc_water"].fillna(0).values[idx] < 0.5)
        self.land = land.reshape(gx.shape)
        z = d["elevation"].values.astype(float)
        ok = np.isfinite(z)
        tz = cKDTree(np.column_stack([d["longitude"][ok] * k, d["latitude"][ok]]))
        dd, ii = tz.query(np.column_stack([gx.ravel() * k, gy.ravel()]), k=4)
        w = 1 / np.maximum(dd, 1e-6) ** 2
        elev = (z[ok][ii] * w).sum(1) / w.sum(1)
        elev = np.where(self.land.ravel(), elev, 0.0).reshape(gx.shape)
        num = gaussian_filter(elev * self.land, 2.0)
        den = gaussian_filter(self.land.astype(float), 2.0)
        self.elev = np.where(self.land, num / np.maximum(den, 1e-6), np.nan)


def draw(ax, cax, grid, ext, terrain, cmap, norm, label, binary=False):
    lon0, lon1, lat0, lat1 = EXTENT
    ax.set_facecolor(SEA)
    ax.imshow(np.where(terrain.land, 1.0, np.nan), origin="lower",
              extent=(terrain.lon[0], terrain.lon[-1], terrain.lat[0], terrain.lat[-1]),
              cmap=ListedColormap([LAND]), interpolation="nearest", zorder=1)
    im = ax.imshow(np.ma.masked_invalid(grid), extent=ext, origin="upper", cmap=cmap, norm=norm,
                   interpolation="nearest", zorder=2)
    cs = ax.contour(terrain.lon, terrain.lat, terrain.elev, levels=CONTOURS, colors=CONTOUR,
                    linewidths=0.35, alpha=0.75, zorder=3)
    lab = ax.clabel(cs, levels=[v for v in CONTOURS if v in (100, 300, 500)], fmt="%d",
                    fontsize=4.2, inline=True, inline_spacing=1)
    halo = [pe.withStroke(linewidth=1.4, foreground="white")]
    for t in lab:
        t.set_path_effects([pe.withStroke(linewidth=0.9, foreground="white")])
    for name, x, y, ha in PLACES:
        ax.plot(x, y, marker="o", ms=2.4, mfc="black", mec="white", mew=0.5, zorder=6)
        ax.text(x + 0.0035, y + 0.0015, name, fontsize=5.6, ha=ha, va="bottom", zorder=6,
                path_effects=halo)
    for name, x, y in REGIONS:
        ax.text(x, y, name, fontsize=5.6, color="#1f3b57", weight="bold", ha="center",
                va="center", zorder=6, linespacing=0.95, path_effects=halo)
    ax.set_xlim(lon0, lon1); ax.set_ylim(lat0, lat1)
    ax.set_aspect(1 / np.cos(np.radians(0.5 * (lat0 + lat1))))
    ax.set_xticks([32.40, 32.50, 32.60], ["32.40°E", "32.50°E", "32.60°E"])
    ax.set_yticks([34.70, 34.75, 34.80, 34.85], ["34.70°N", "34.75°N", "34.80°N", "34.85°N"])
    km = 5 / (111.320 * np.cos(np.radians(34.77)))
    x1 = lon1 - 0.012
    ax.add_patch(Rectangle((x1 - km, lat0 + 0.0065), km, 0.0016, fc="black", ec="none", zorder=7))
    ax.text(x1 - km / 2, lat0 + 0.0092, "5 km", ha="center", va="bottom", fontsize=5.6, zorder=7,
            path_effects=halo)
    inset = ASSETS / "cyprus_inset.png"
    if inset.exists():
        axi = ax.inset_axes([0.010, 0.015, 0.30, 0.19], zorder=8)
        axi.imshow(np.asarray(Image.open(inset).convert("RGB")), interpolation="bilinear",
                   aspect="auto")
        axi.set_xticks([]); axi.set_yticks([])
    cb = plt.colorbar(im, cax=cax)
    if binary:
        cb.set_ticks([0, 0.5, 1])
    cb.set_label(label, fontsize=6)
    cb.outline.set_linewidth(0.5)
    cax.tick_params(labelsize=5.8)


def figure(path, *args, **kw):
    fig = plt.figure(figsize=(82.5 * MM, 49.5 * MM))
    ax = fig.add_axes([0.152, 0.080, 0.676, 0.900])
    cax = fig.add_axes([0.845, 0.080, 0.026, 0.900])
    draw(ax, cax, *args, **kw)
    ax.apply_aspect()
    p = ax.get_position()
    cax.set_position([p.x1 + 0.016, p.y0, 0.026, p.height])
    fig.savefig(path, dpi=600)
    plt.close(fig)
    print("written", path)


def forest_plot(path, main, greenup, robustness):
    """Figure 3: estimates and future-treatment placebos of all pairs."""
    est = pd.concat([pd.read_csv(main / "ate_results.csv"), pd.read_csv(greenup / "ate_results.csv")])
    lead = pd.concat([pd.read_csv(robustness / f"lead_placebo_{s}.csv") for s in "AB"])
    est, lead = (d.set_index(["treatment", "outcome"]) for d in (est, lead))
    rows = [("irrigation_proxy", "Irrigation"), ("sowing_onset", "Sowing onset"),
            ("cover_crop_proxy", "Cover crop"), ("fertilisation_proxy", "Fertilisation"),
            ("rotation_proxy", "Rotation")]
    cols = [("peak_evi", "Peak EVI"), ("ndvi_integral", "NDVI integral"),
            ("greenup_rate", "Green-up rate")]
    red = "#c0504d"
    fig, axes = plt.subplots(1, 3, figsize=(5.86, 2.94), sharey=True)
    for ax, (o, title) in zip(axes, cols):
        ax.axvline(0, color="grey", lw=1.2, zorder=0)
        for i, (t, _) in enumerate(rows):
            e, p = est.loc[(t, o)], lead.loc[(t, o)]
            k = e["std_effect_per_sd"] / e["theta"]
            sig = e["ci_low"] * e["ci_high"] > 0
            ax.plot([e["ci_low"] * k, e["ci_high"] * k], [i - 0.14] * 2, color="black", lw=1.4)
            ax.plot(e["theta"] * k, i - 0.14, "o", ms=5, mec="black", mew=1.2,
                    mfc="black" if sig else "white", zorder=3)
            ax.plot([p["ci_low"] * k, p["ci_high"] * k], [i + 0.16] * 2, color=red, lw=1.1)
            ax.plot(p["theta_lead"] * k, i + 0.16, "s", ms=4.2, color=red, zorder=3)
        ax.set_title(title, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7)
    axes[0].set_yticks(range(len(rows)), [r[1] for r in rows], fontsize=7.5)
    axes[0].set_ylim(len(rows) - 0.45, -0.65)
    fig.supxlabel("SD of outcome per SD of proxy", fontsize=7.5, y=0.135)
    h = [plt.Line2D([], [], color="black", marker="o", ms=5, lw=1.4),
         plt.Line2D([], [], color="black", marker="o", ms=5, lw=1.4, mfc="white", mew=1.2),
         plt.Line2D([], [], color=red, marker="s", ms=4.2, lw=1.1)]
    fig.legend(h, ["estimate, 95% CI excludes 0", "estimate, 95% CI includes 0",
                   "future-treatment placebo"], loc="lower center", ncol=3, frameon=False, fontsize=7)
    fig.subplots_adjust(left=0.145, right=0.985, top=0.93, bottom=0.27, wspace=0.12)
    fig.savefig(path)
    plt.close(fig)
    print("written", path)


def pct_norm(a, centre=False):
    lo, hi = np.nanpercentile(a, [2, 98])
    if centre:
        m = max(abs(lo), abs(hi))
        return TwoSlopeNorm(vmin=-m, vcenter=0, vmax=m)
    return Normalize(lo, hi)


def cells_to_grid(csv, col, ref_shape, ext):
    """Cell-level table (longitude, latitude, value) on the grid of a GeoTIFF."""
    d = pd.read_csv(csv)
    ny, nx = ref_shape
    x0, x1, y0, y1 = ext
    j = np.clip(((d["longitude"] - x0) / (x1 - x0) * nx).astype(int), 0, nx - 1)
    i = np.clip(((y1 - d["latitude"]) / (y1 - y0) * ny).astype(int), 0, ny - 1)
    g = np.full(ref_shape, np.nan)
    g[i, j] = d[col]
    return g


def main():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--main", required=True)
    p.add_argument("--greenup", required=True)
    p.add_argument("--robustness", required=True)
    p.add_argument("--output-dir", default="figures_article")
    a = p.parse_args()
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    M, B, R = Path(a.main), Path(a.greenup), Path(a.robustness)
    ter = Terrain(R / "map_layers.csv.gz")
    forest_plot(out / "fig3_forest.pdf", M, B, R)

    for name, prox, cmap, lab in [
            ("fig2a_irrigation_proxy", "irrigation_proxy", "Blues", "Median NDVI, July to September"),
            ("fig2b_fertilisation_proxy", "fertilisation_proxy", "YlOrBr", "CCCI, January to February"),
            ("figS2a_sowing_onset", "sowing_onset", "plasma_r", "Onset (days after 1 October)"),
            ("figS2b_cover_crop", "cover_crop_proxy", "Greens", "Share of seasons with cover"),
            ("figS2c_rotation", "rotation_proxy", "Purples", "RMS difference of NDVI")]:
        g, ext = read_tif(M / "maps" / f"raw_{prox}.tif")
        binary = prox == "cover_crop_proxy"
        figure(out / f"{name}.pdf", g, ext, ter, cmap, Normalize(0, 1) if binary else pct_norm(g),
               lab, binary=binary)

    ate = pd.concat([pd.read_csv(M / "ate_results.csv"), pd.read_csv(B / "ate_results.csv")])
    ate = ate.set_index(["treatment", "outcome"])
    lab = "Conditional estimate (SD per SD)"
    for name, t, o, run in [
            ("fig4a_cate_irrigation_ndvi_integral", "irrigation_proxy", "ndvi_integral", M),
            ("figS3a_cate_irrigation_peak_evi", "irrigation_proxy", "peak_evi", M),
            ("figS3b_cate_sowing_ndvi_integral", "sowing_onset", "ndvi_integral", M),
            ("figS3c_cate_rotation_peak_evi", "rotation_proxy", "peak_evi", M),
            ("figS3d_cate_rotation_ndvi_integral", "rotation_proxy", "ndvi_integral", M),
            ("figS3e_cate_rotation_greenup_rate", "rotation_proxy", "greenup_rate", B),
            ("figS3f_cate_fertilisation_greenup_rate", "fertilisation_proxy", "greenup_rate", B)]:
        g, ext = read_tif(run / "maps" / f"cate_{t}__{o}.tif")
        k = ate.loc[(t, o), "sd_T"] / ate.loc[(t, o), "sd_Y"]
        figure(out / f"{name}.pdf", g * k, ext, ter, "RdYlGn", pct_norm(g * k, True), lab)
        if name.startswith("fig4a"):
            norm = pct_norm(g * k, True)
            f = R / "forest" / "cells_no_imputed_ndvi_integral.csv"
            if f.exists():                      # same colour scale as panel (a)
                gn = cells_to_grid(f, "std_cate", g.shape, ext)
                figure(out / "fig4b_cate_irrigation_ndvi_integral_observed_weather.pdf",
                       gn, ext, ter, "RdYlGn", norm, lab)


if __name__ == "__main__":
    main()
