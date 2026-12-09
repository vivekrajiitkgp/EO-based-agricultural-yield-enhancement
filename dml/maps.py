"""
dml/maps.py
-----------
Produce and export spatial effect maps for the DML causal inference pipeline.

Three output types per treatment-outcome pair:
    cate_{treatment}__{outcome}.png: CATE + uncertainty (two-panel)
    uplift_{treatment}__{outcome}.png: three-colour uplift zone map
    cate_{treatment}__{outcome}.tif: CATE GeoTIFF for QGIS/GEE

One additional output per treatment proxy:
    raw_{treatment}.png: raw proxy spatial distribution
    raw_{treatment}.tif: raw proxy GeoTIFF

One summary figure for all treatment-outcome ATE pairs:
    ate_summary.png

Usage:
    from dml.maps import produce_all_maps, plot_raw_treatment_maps

    plot_raw_treatment_maps(data, output_dir="dml_outputs/maps")
    produce_all_maps(effects, data, output_dir="dml_outputs/maps")
"""

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import TwoSlopeNorm, Normalize
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import geopandas as gpd

try:
    import contextily as ctx
    HAS_CTX = True
except ImportError:
    HAS_CTX = False

try:
    import rasterio
    from rasterio.transform import from_bounds
    from rasterio.crs import CRS as RioCRS
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False

try:
    from dml.pubmaps import render_cate_publication, SUGGESTED_CAPTION
    HAS_PUBMAPS = True
except Exception:
    HAS_PUBMAPS = False
    SUGGESTED_CAPTION = ("* Outside the WorldCereal cereal mask, or no valid observations.")

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

UPLIFT_HIGH_THRESH = 0.5    # CATE > +0.5 SD: high positive response zone
UPLIFT_LOW_THRESH  = -0.5   # CATE < -0.5 SD: negative response zone
FIG_DPI            = 150
CATE_CMAP          = "RdYlGn"
UNCERTAINTY_CMAP   = "YlOrRd"

# Colourmap and axis label for each raw treatment proxy
TREATMENT_CMAPS = {
    "irrigation_proxy"   : "Blues",
    "sowing_doy"         : "plasma_r",
    "sowing_onset"       : "plasma_r",
    "cover_crop_proxy"   : "Greens",
    "fertilisation_proxy": "YlOrBr",
    "rotation_proxy"     : "Purples",
}

TREATMENT_LABELS = {
    # v1 (legacy) definitions, as in the submitted manuscript
    "irrigation_proxy"   : "Irrigation proxy",
    "sowing_doy"         : "Sowing proxy (timing of the annual NDVI minimum, day of year)",
    "cover_crop_proxy"   : "Cover-crop proxy (summer vegetation, 0/1)",
    "fertilisation_proxy": "Fertilisation proxy",
    "rotation_proxy"     : "Rotation proxy",
    # v2 definitions (dml/proxies.py)
    "sowing_onset"       : "Green-up onset (days after 1 October)",
}
TREATMENT_LABELS_V2 = {
    "irrigation_proxy"   : "Irrigation proxy (dry-season summer NDVI)",
    "sowing_onset"       : "Green-up onset (days after 1 October)",
    "cover_crop_proxy"   : "Summer soil cover, radar VH-VV >= -7 dB (0/1)",
    "fertilisation_proxy": "Fertilisation proxy (CCCI, 1 Jan to 15 Feb)",
    "rotation_proxy"     : "Rotation proxy (RMS change of Oct to Jan NDVI profile)",
}


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def build_geodataframe(data, cate_result):
    """
    Merge CATE estimates with spatial coordinates into a GeoDataFrame.

    Parameters
    ----------
    data : ParcelData
    cate_result : CATEResult

    Returns
    -------
    gpd.GeoDataFrame
        One row per grid cell with cate, ci_low, ci_high, ci_width, uplift.
    """
    df = pd.DataFrame({
        "longitude": data.coords["longitude"].values,
        "latitude" : data.coords["latitude"].values,
        "cate"     : cate_result.cate,
        "ci_low"   : cate_result.cate_ci_low,
        "ci_high"  : cate_result.cate_ci_high,
    }).dropna()

    df["ci_width"] = df["ci_high"] - df["ci_low"]

    cate_std = df["cate"].std()
    df["uplift"] = "neutral"
    df.loc[df["cate"] >  UPLIFT_HIGH_THRESH * cate_std, "uplift"] = "positive"
    df.loc[df["cate"] <  UPLIFT_LOW_THRESH  * cate_std, "uplift"] = "negative"

    gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["longitude"], df["latitude"]),
        crs="EPSG:4326",
    )
    return gdf


def _append_uplift_counts(gdf, treatment, outcome, csv_path):
    """
    Record band counts at two levels, because multi-season inputs carry one
    row per location AND season:
      rows: classification of cell-season rows;
      locations: CATE averaged over seasons per location, classified with
                   the same +/-0.5 SD rule on the location-level SD.
    """
    loc = (gdf.assign(klon=gdf["longitude"].round(6), klat=gdf["latitude"].round(6))
              .groupby(["klon", "klat"])["cate"].mean())
    sd = loc.std()
    loc_band = np.where(loc > UPLIFT_HIGH_THRESH * sd, "positive",
               np.where(loc < UPLIFT_LOW_THRESH * sd, "negative", "neutral"))
    row = {"treatment": treatment, "outcome": outcome,
           "rows_total": len(gdf),
           **{f"rows_{b}": int((gdf["uplift"] == b).sum())
              for b in ("positive", "neutral", "negative")},
           "locations_total": int(len(loc)),
           **{f"locations_{b}": int((loc_band == b).sum())
              for b in ("positive", "neutral", "negative")}}
    df = pd.DataFrame([row])
    header = not Path(csv_path).exists()
    df.to_csv(csv_path, mode="a", header=header, index=False)


def _try_add_basemap(ax, crs="EPSG:3857"):
    """Add CartoDB Positron basemap; silently skip if contextily unavailable."""
    if not HAS_CTX:
        return
    try:
        ctx.add_basemap(ax, crs=crs,
                        source=ctx.providers.CartoDB.Positron, zoom=9)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# CATE map (two-panel: effect + uncertainty)
# ---------------------------------------------------------------------------

def plot_cate_map(gdf, treatment, outcome, output_path, aoi_gdf=None):
    """
    Produce a two-panel CATE map: heterogeneous effects (left) and
    95% CI width as uncertainty (right).

    Parameters
    ----------
    gdf : gpd.GeoDataFrame: output of build_geodataframe()
    treatment : str
    outcome : str
    output_path : Path
    aoi_gdf : gpd.GeoDataFrame, optional
    """
    gdf_wm = gdf.to_crs(epsg=3857)
    aoi_wm = aoi_gdf.to_crs(epsg=3857) if aoi_gdf is not None else None

    vabs   = np.nanpercentile(np.abs(gdf["cate"].values), 95)
    if not np.isfinite(vabs) or vabs <= 0:
        # Degenerate CATE distribution: the 95th percentile of |CATE| is
        # zero or undefined. This happens for treatments with very weak
        # or near-constant signal (e.g. irrigation_proxy in an AOI where
        # 99%+ of cells have near-zero treatment intensity). TwoSlopeNorm
        # requires vmin < vcenter < vmax strictly, so a zero-width range
        # crashes it. Fall back to a small fixed half-width so the map
        # still renders, with all values appearing near the centre colour,
        # which is the visually correct representation of "no detectable
        # spatial heterogeneity".
        vabs = max(np.nanmax(np.abs(gdf["cate"].values)), 1e-6) if len(gdf) else 1e-6
        if vabs <= 0:
            vabs = 1e-6
    norm   = TwoSlopeNorm(vmin=-vabs, vcenter=0, vmax=vabs)
    u_max  = np.nanpercentile(gdf["ci_width"].values, 95)
    if not np.isfinite(u_max) or u_max <= 0:
        u_max = max(np.nanmax(gdf["ci_width"].values), 1e-6) if len(gdf) else 1e-6
        if u_max <= 0:
            u_max = 1e-6

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # --- Left: CATE ---
    sc0 = axes[0].scatter(
        gdf_wm.geometry.x, gdf_wm.geometry.y,
        c=gdf["cate"].values, cmap=CATE_CMAP, norm=norm,
        s=35, alpha=0.85, linewidths=0.2, edgecolors="grey",
    )
    if aoi_wm is not None:
        aoi_wm.boundary.plot(ax=axes[0], color="black", linewidth=0.8)
    _try_add_basemap(axes[0])
    cb0 = plt.colorbar(sc0, ax=axes[0], fraction=0.03, pad=0.04)
    cb0.set_label("CATE (effect size)", fontsize=9)
    axes[0].set_title(
        f"Heterogeneous Effect\n{treatment.replace('_', ' ')} → {outcome}",
        fontsize=10, pad=10,
    )
    axes[0].set_axis_off()

    # --- Right: uncertainty ---
    sc1 = axes[1].scatter(
        gdf_wm.geometry.x, gdf_wm.geometry.y,
        c=gdf["ci_width"].values,
        cmap=UNCERTAINTY_CMAP, vmin=0, vmax=u_max,
        s=35, alpha=0.85, linewidths=0.2, edgecolors="grey",
    )
    if aoi_wm is not None:
        aoi_wm.boundary.plot(ax=axes[1], color="black", linewidth=0.8)
    _try_add_basemap(axes[1])
    cb1 = plt.colorbar(sc1, ax=axes[1], fraction=0.03, pad=0.04)
    cb1.set_label("95% CI width (uncertainty)", fontsize=9)
    axes[1].set_title("Estimation Uncertainty\n(95% CI width)", fontsize=10, pad=10)
    axes[1].set_axis_off()

    plt.suptitle(
        f"CausalForestDML: {treatment.replace('_',' ')} on {outcome}",
        fontsize=12, y=1.01,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Uplift zone map (three-colour)
# ---------------------------------------------------------------------------

def plot_uplift_map(gdf, treatment, outcome, output_path, aoi_gdf=None):
    """
    Three-colour uplift classification map:
        green: positive response zone (CATE > +0.5 SD)
        red: negative response zone (CATE < -0.5 SD)
        grey: neutral zone
    """
    gdf_wm = gdf.to_crs(epsg=3857)
    aoi_wm = aoi_gdf.to_crs(epsg=3857) if aoi_gdf is not None else None

    colour_map = {"positive": "#2ca02c", "neutral": "#aec7e8", "negative": "#d62728"}
    colours = gdf["uplift"].map(colour_map).values

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(
        gdf_wm.geometry.x, gdf_wm.geometry.y,
        c=colours, s=40, alpha=0.85, linewidths=0.2, edgecolors="grey",
    )
    if aoi_wm is not None:
        aoi_wm.boundary.plot(ax=ax, color="black", linewidth=0.8)
    _try_add_basemap(ax)

    n_pos = (gdf["uplift"] == "positive").sum()
    n_neg = (gdf["uplift"] == "negative").sum()
    n_neu = (gdf["uplift"] == "neutral").sum()
    legend_patches = [
        mpatches.Patch(color="#2ca02c", label=f"Estimate > +0.5 SD (n={n_pos})"),
        mpatches.Patch(color="#aec7e8", label=f"Within +/-0.5 SD   (n={n_neu})"),
        mpatches.Patch(color="#d62728", label=f"Estimate < -0.5 SD (n={n_neg})"),
    ]
    ax.legend(handles=legend_patches, loc="lower left", fontsize=9,
              framealpha=0.9)
    ax.set_title(
        f"Sign classes of conditional estimates: {treatment.replace('_',' ')} -> {outcome}\n"
        f"(+/-{UPLIFT_HIGH_THRESH} SD of the estimates; descriptive, not significance tests)",
        fontsize=11, pad=10,
    )
    ax.set_axis_off()

    plt.tight_layout()
    fig.savefig(output_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# CATE GeoTIFF export
# ---------------------------------------------------------------------------

def export_cate_geotiff(gdf, treatment, outcome, output_path, scale_m=1000):
    """
    Rasterise CATE point estimates onto a regular grid and write a GeoTIFF.

    Uses nearest-neighbour assignment: exact for regular GEE grid outputs.
    Falls back silently if rasterio is not installed.
    """
    if not HAS_RASTERIO:
        return

    lon = gdf["longitude"].values
    lat = gdf["latitude"].values
    cate = gdf["cate"].values

    from dml._raster import points_to_grid
    grid, (lon_min, lat_min, lon_max, lat_max), n_rows, n_cols = \
        points_to_grid(lon, lat, cate, scale_m)

    transform = from_bounds(lon_min, lat_min, lon_max, lat_max, n_cols, n_rows)

    with rasterio.open(
        output_path, "w",
        driver="GTiff", height=n_rows, width=n_cols,
        count=1, dtype="float32",
        crs=RioCRS.from_epsg(4326),
        transform=transform,
        nodata=np.nan,
    ) as dst:
        dst.write(grid, 1)
        dst.update_tags(treatment=treatment, outcome=outcome)


# ---------------------------------------------------------------------------
# ATE summary chart
# ---------------------------------------------------------------------------

def plot_ate_summary(ate_table, output_path):
    """
    Horizontal bar chart summarising ATE for all treatment-outcome pairs.
    Solid bars = significant (p < 0.05); hollow bars = not significant.
    Green = positive; red = negative; grey = not significant.
    """
    df = ate_table.copy()
    df["label"] = df["treatment"].str.replace("_", " ") + " → " + df["outcome"]

    colours = []
    for _, row in df.iterrows():
        if not row["significant"]:
            colours.append("#cccccc")
        elif row["ATE"] >= 0:
            colours.append("#2ca02c")
        else:
            colours.append("#d62728")

    fig, ax = plt.subplots(figsize=(10, max(6, len(df) * 0.45)))
    bars = ax.barh(
        df["label"], df["ATE"],
        xerr=df["SE"] * 1.96,
        color=colours, edgecolor="black", linewidth=0.6,
        error_kw={"elinewidth": 1.2, "ecolor": "black", "capsize": 3},
    )
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Average Treatment Effect (ATE)", fontsize=11)
    ax.set_title("DML Average Treatment Effects\n(bars: 95% CI; grey = not significant)",
                 fontsize=12, pad=12)
    ax.invert_yaxis()
    plt.tight_layout()
    fig.savefig(output_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Raw treatment proxy maps
# ---------------------------------------------------------------------------

def _export_raw_geotiff(gdf, value_col, output_path, scale_m=1000):
    """Rasterise a raw proxy column to GeoTIFF. Mirrors export_cate_geotiff."""
    if not HAS_RASTERIO:
        return

    lon  = gdf["longitude"].values
    lat  = gdf["latitude"].values
    vals = gdf[value_col].values

    from dml._raster import points_to_grid
    grid, (lon_min, lat_min, lon_max, lat_max), n_rows, n_cols = \
        points_to_grid(lon, lat, vals, scale_m)

    transform = from_bounds(lon_min, lat_min, lon_max, lat_max, n_cols, n_rows)
    with rasterio.open(
        output_path, "w",
        driver="GTiff", height=n_rows, width=n_cols,
        count=1, dtype="float32",
        crs=RioCRS.from_epsg(4326),
        transform=transform,
        nodata=np.nan,
    ) as dst:
        dst.write(grid, 1)
        dst.update_tags(variable=value_col)


def plot_raw_treatment_maps(data, output_dir, scale_m=1000,
                             export_geotiff=True, verbose=True):
    """
    Produce spatial maps of each raw treatment proxy variable BEFORE DML.

    Shows what each treatment proxy looks like in space before any causal
    modelling, as context for reading the effect maps.

    Outputs per treatment:
        raw_{treatment}.png: single-panel choropleth (2nd percentile
                               to 98th percentile colour stretch)
        raw_{treatment}.tif: GeoTIFF for QGIS/GEE (if rasterio present)

    Parameters
    ----------
    data : ParcelData
        Must contain .T (treatment DataFrame) and .coords (lon/lat).
    output_dir : str or Path
    scale_m : int
        Pixel size for GeoTIFF rasterisation in metres. Default 1000.
    export_geotiff : bool
        Write GeoTIFF alongside the PNG. Default True.
    verbose : bool
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    lons = data.coords["longitude"].values
    lats = data.coords["latitude"].values

    print(f"\n[maps] Producing raw treatment proxy maps "
          f"({len(data.T.columns)} treatments)...")

    for treatment in data.T.columns:
        # Use unscaled original values stored in data.T_raw if available,
        # otherwise fall back to the (possibly scaled) data.T values.
        if hasattr(data, "T_raw") and treatment in data.T_raw.columns:
            vals = data.T_raw[treatment].values
        else:
            vals = data.T[treatment].values

        cmap_name = TREATMENT_CMAPS.get(treatment, "viridis")
        _labels = (TREATMENT_LABELS_V2 if getattr(data, "spec", None) == "v2"
                   else TREATMENT_LABELS)
        label     = _labels.get(treatment,
                      treatment.replace("_", " ").title())

        df = pd.DataFrame({
            "longitude": lons,
            "latitude" : lats,
            "value"    : vals,
        }).dropna()

        gdf = gpd.GeoDataFrame(
            df,
            geometry=gpd.points_from_xy(df["longitude"], df["latitude"]),
            crs="EPSG:4326",
        )
        gdf_wm = gdf.to_crs(epsg=3857)

        vmin, vmax = np.nanpercentile(df["value"].values, [2, 98])
        # Avoid degenerate stretch
        if np.isclose(vmin, vmax):
            vmin = df["value"].min()
            vmax = df["value"].max()

        norm = Normalize(vmin=vmin, vmax=vmax)

        fig, ax = plt.subplots(figsize=(10, 8))
        sc = ax.scatter(
            gdf_wm.geometry.x, gdf_wm.geometry.y,
            c=df["value"].values, cmap=cmap_name, norm=norm,
            s=40, alpha=0.85, linewidths=0.3, edgecolors="grey",
        )
        _try_add_basemap(ax)

        cbar = plt.colorbar(sc, ax=ax, fraction=0.03, pad=0.04)
        cbar.set_label(label, fontsize=10)

        n_valid = df["value"].notna().sum()
        mean_v  = df["value"].mean()
        ax.set_title(
            f"Raw Treatment Proxy: {label}\n"
            f"n={n_valid:,} cells  |  mean={mean_v:.4f}  |  "
            f"[p2={vmin:.4f}, p98={vmax:.4f}]",
            fontsize=10, pad=12,
        )
        ax.set_axis_off()

        plt.tight_layout()
        out_png = output_dir / f"raw_{treatment}.png"
        fig.savefig(out_png, dpi=FIG_DPI, bbox_inches="tight")
        plt.close(fig)

        if verbose:
            print(f"  [raw] {treatment:30s}  ->  {out_png.name}")

        if export_geotiff:
            out_tif = output_dir / f"raw_{treatment}.tif"
            _export_raw_geotiff(gdf, "value", out_tif, scale_m)
            if verbose:
                print(f"  [raw] {treatment:30s}  ->  {out_tif.name}")

    print(f"[maps] Raw proxy maps complete.")


# ---------------------------------------------------------------------------
# Master orchestrator
# ---------------------------------------------------------------------------

def produce_all_maps(effects, data, output_dir="dml_outputs/maps",
                     aoi_gdf=None, scale_m=1000,
                     export_geotiff=True, export_raw_proxies=True,
                     publication_maps=True, country=None, verbose=True):
    """
    Produce all output maps for a completed DML run.

    Parameters
    ----------
    effects : AllEffects
        Output of dml.estimator.fit_all_effects().
    data : ParcelData
    output_dir : str or Path
    aoi_gdf : gpd.GeoDataFrame, optional
        AOI boundary for overlay lines.
    scale_m : int
        Grid resolution for GeoTIFF rasterisation in metres.
    export_geotiff : bool
        Export CATE GeoTIFFs. Default True.
    export_raw_proxies : bool
        Export raw treatment proxy maps before DML.
        Default True.
    verbose : bool

    Returns
    -------
    dict
        {(treatment, outcome): output_paths} mapping.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Raw treatment proxy maps (before DML) ---
    if export_raw_proxies:
        plot_raw_treatment_maps(data, output_dir, scale_m=scale_m,
                                export_geotiff=export_geotiff, verbose=verbose)

    # --- ATE summary chart ---
    ate_path = output_dir / "ate_summary.png"
    plot_ate_summary(effects.ate_table, ate_path)
    if verbose:
        print(f"[maps] ATE summary saved: {ate_path}")

    outputs = {}

    # --- Per treatment-outcome CATE maps ---
    (Path(output_dir) / "uplift_counts.csv").unlink(missing_ok=True)
    for cate_result in effects.cate_results:
        treatment = cate_result.treatment
        outcome   = cate_result.outcome
        stem      = f"{treatment}__{outcome}"

        if verbose:
            print(f"\n[maps] {treatment} -> {outcome}")

        gdf = build_geodataframe(data, cate_result)

        if len(gdf) == 0:
            # Degenerate treatment (no residual variance): CATE is
            # entirely NaN and was dropped by build_geodataframe's
            # dropna(). There is nothing to plot; skip map generation
            # for this pair rather than crashing inside the percentile
            # calculations in plot_cate_map / plot_uplift_map.
            if verbose:
                print(f"    [maps] SKIPPED: no valid CATE values for "
                      f"{treatment} -> {outcome} (degenerate treatment "
                      f"in this AOI).")
            outputs[(treatment, outcome)] = {
                "cate_map": None, "uplift_map": None, "geotiff": None,
            }
            continue

        cate_path = output_dir / f"cate_{stem}.png"
        made_pub = False
        if publication_maps and HAS_PUBMAPS:
            try:
                made_pub = render_cate_publication(
                    gdf, treatment, outcome, cate_path,
                    scale_m=scale_m, country=country,
                )
            except Exception as exc:
                if verbose:
                    print(f"    [maps] publication renderer failed "
                          f"({exc}); using the two-panel map.")
                made_pub = False
        if not made_pub:
            plot_cate_map(gdf, treatment, outcome, cate_path, aoi_gdf)

        uplift_path = output_dir / f"uplift_{stem}.png"
        plot_uplift_map(gdf, treatment, outcome, uplift_path, aoi_gdf)
        _append_uplift_counts(gdf, treatment, outcome,
                              output_dir / "uplift_counts.csv")

        tiff_path = None
        if export_geotiff:
            tiff_path = output_dir / f"cate_{stem}.tif"
            export_cate_geotiff(gdf, treatment, outcome, tiff_path, scale_m)

        outputs[(treatment, outcome)] = {
            "cate_map"  : cate_path,
            "uplift_map": uplift_path,
            "geotiff"   : tiff_path,
        }

        if verbose:
            print(f"  CATE map   : {cate_path.name}")
            print(f"  Uplift map : {uplift_path.name}")
            if tiff_path:
                print(f"  GeoTIFF    : {tiff_path.name}")

    if verbose:
        print(f"\n[maps] All outputs saved to: {output_dir}")

    return outputs


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    from dml.data      import load_parcel_data
    from dml.nuisance  import fit_nuisance_models
    from dml.estimator import fit_all_effects

    if len(sys.argv) < 2:
        print("Usage: python -m dml.maps <path_to_parcel_csv>")
        sys.exit(1)

    data      = load_parcel_data(sys.argv[1], verbose=True)
    print("\n[test] Producing raw proxy maps only...")
    plot_raw_treatment_maps(data, output_dir="outputs/maps_test",
                            scale_m=1000, verbose=True)
    print("Done.")
