"""
plot_proxy_maps.py
------------------
Visualise the raw treatment proxy layers directly from the exported
GeoTIFF stacks, before any DML processing. Produces one spatial map
per treatment proxy per season, showing the proxy value distribution
across the AOI.

This shows the raw irrigation
proxy (and other proxies) showing what the satellite-derived treatment
variable looks like spatially, independent of any causal effect estimate.

Usage:
    python plot_proxy_maps.py \
        --input downloads/agri_causal_paphos/1000m \
        --output proxy_maps \
        --aoi paphos

    python plot_proxy_maps.py \
        --input downloads/agri_causal_nicosia_peristerona/100m \
        --output proxy_maps_nicosia \
        --season 2021
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import contextily as ctx
import geopandas as gpd
import rioxarray as rxr
import xarray as xr
from shapely.geometry import Point

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Band definitions matching ALL_BANDS order in stack.py
# ---------------------------------------------------------------------------

HARMONIC_BANDS = [
    f"{idx}_{coef}"
    for idx in ["NDVI","EVI","NDWI","LSWI","VV","VH","VV_VH_ratio"]
    for coef in ["c0","c1","cos1","sin1","cos2","sin2"]
]   # 42 bands

TREATMENT_BANDS = [
    "irrigation_proxy",
    "sowing_doy",
    "cover_crop_proxy",
    "fertilisation_proxy",
    "rotation_proxy",
]   # 5 bands

OUTCOME_BANDS = [
    "peak_evi",
    "ndvi_integral",
    "greenup_rate",
]   # 3 bands

SOIL_BANDS   = ["bdod","cec","clay","sand","soc","phh2o"]      # 6 bands
TERRAIN_BANDS= ["elevation","slope","aspect"]                   # 3 bands
COORD_BANDS  = ["longitude","latitude"]                         # 2 bands

ALL_BANDS = (HARMONIC_BANDS + TREATMENT_BANDS + OUTCOME_BANDS +
             SOIL_BANDS + TERRAIN_BANDS + COORD_BANDS)          # 61 total

# Proxy display settings: (colormap, label, vmin, vmax, description)
PROXY_DISPLAY = {
    "irrigation_proxy": (
        "RdYlBu", "Irrigation intensity (0 = rainfed, 1 = irrigated)",
        0.0, 1.0,
        "Dry-season NDVI ratio combined with SAR VH soil moisture signal.\n"
        "Values near 1 indicate persistent greenness through summer drought.\n"
        "Basis: Bazzi et al. 2019; Dari et al. 2022."
    ),
    "sowing_doy": (
        "RdYlGn_r", "Estimated sowing date (day of year)",
        180, 330,
        "Harmonic phase angle of annual NDVI cycle, converted to day-of-year.\n"
        "Lower values indicate earlier sowing (autumn onset).\n"
        "Basis: Boschetti et al. 2009; Vrieling et al. 2011."
    ),
    "cover_crop_proxy": (
        "Greens", "Cover cropping probability (binary 0/1)",
        0.0, 1.0,
        "NDVI presence during fallow window (Jul to Sep) excluding irrigated cells.\n"
        "Value 1 indicates vegetated fallow consistent with cover cropping.\n"
        "Basis: Blickensdrfer et al. 2022; Witmer et al. 2021."
    ),
    "fertilisation_proxy": (
        "YlGn", "Fertilisation intensity (0 = low, 1 = high)",
        0.0, 1.0,
        "Normalised combination of NDVI harmonic trend slope (c1)\n"
        "and peak growing-season NDVI. Higher values indicate faster\n"
        "greenup and greater peak canopy density.\n"
        "Note: circularity risk with NDVI-based outcomes (see sensitivity analysis).\n"
        "Basis: Clevers and Gitelson 2013; Jin et al. 2017."
    ),
    "rotation_proxy": (
        "PuOr", "Crop rotation intensity (inter-annual NDVI SD)",
        0.0, 0.3,
        "Standard deviation of peak-season NDVI across all available years.\n"
        "Higher values indicate greater inter-annual variation, consistent\n"
        "with crop switching. Note: noisy proxy; confounded by climate variability.\n"
        "Basis: Muller et al. 2021; Griffiths et al. 2019."
    ),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _find_tifs(input_dir):
    tifs = sorted(Path(input_dir).glob("*.tif"))
    if not tifs:
        raise FileNotFoundError(f"No .tif files found in {input_dir}")
    return tifs


def _load_proxy_band(tif_path, band_name):
    """Load one named band from a multi-band GeoTIFF."""
    da = rxr.open_rasterio(tif_path, masked=True)
    band_names = ALL_BANDS[:da.shape[0]]

    if band_name not in band_names:
        raise ValueError(f"Band '{band_name}' not found. Available: {band_names}")

    idx = band_names.index(band_name)
    band = da.isel(band=idx)
    return band


def _make_geodataframe(band_da):
    """Convert a DataArray to a GeoDataFrame of valid points."""
    vals   = band_da.values
    lons   = band_da.x.values
    lats   = band_da.y.values

    lon_grid, lat_grid = np.meshgrid(lons, lats)
    mask = np.isfinite(vals)

    gdf = gpd.GeoDataFrame({
        "value"   : vals[mask],
        "geometry": [Point(x, y) for x, y in
                     zip(lon_grid[mask], lat_grid[mask])],
    }, crs="EPSG:4326")

    return gdf


def _plot_proxy(band_da, proxy_name, season_year, output_dir, aoi_name):
    """Produce a single proxy map with basemap."""
    cmap_name, label, vmin, vmax, description = PROXY_DISPLAY[proxy_name]
    cmap = plt.get_cmap(cmap_name)

    gdf = _make_geodataframe(band_da)
    gdf_webm = gdf.to_crs(epsg=3857)

    fig, ax = plt.subplots(1, 1, figsize=(10, 9))

    gdf_webm.plot(
        ax        = ax,
        column    = "value",
        cmap      = cmap,
        vmin      = vmin,
        vmax      = vmax,
        markersize= 4,
        legend    = True,
        legend_kwds={
            "label"      : label,
            "orientation": "vertical",
            "shrink"     : 0.7,
            "pad"        : 0.02,
        },
        alpha  = 0.85,
    )

    try:
        ctx.add_basemap(ax, source=ctx.providers.CartoDB.Positron, zoom=11)
    except Exception:
        pass  # offline or tile fetch failed

    ax.set_axis_off()
    ax.set_title(
        f"Raw proxy: {proxy_name.replace('_', ' ')}\n"
        f"AOI: {aoi_name}   Season: {season_year}",
        fontsize=13, pad=10
    )

    # Add description text below map
    fig.text(0.5, 0.01, description,
             ha="center", va="bottom", fontsize=8.5,
             color="#444444", wrap=True,
             bbox=dict(boxstyle="round,pad=0.4", fc="white", alpha=0.7))

    out_path = Path(output_dir) / f"proxy_{proxy_name}_{aoi_name}_{season_year}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    print(f"  Saved: {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# All-proxy summary panel
# ---------------------------------------------------------------------------

def _plot_proxy_panel(tif_path, season_year, output_dir, aoi_name):
    """5-panel summary of all treatment proxies for one season."""
    fig, axes = plt.subplots(1, 5, figsize=(22, 5))
    fig.suptitle(
        f"Treatment proxy distributions   |   AOI: {aoi_name}   Season: {season_year}",
        fontsize=13, y=1.02
    )

    for ax, proxy_name in zip(axes, TREATMENT_BANDS):
        try:
            band_da  = _load_proxy_band(tif_path, proxy_name)
            gdf      = _make_geodataframe(band_da)
            gdf_webm = gdf.to_crs(epsg=3857)

            cmap_name, label, vmin, vmax, _ = PROXY_DISPLAY[proxy_name]
            gdf_webm.plot(
                ax        = ax,
                column    = "value",
                cmap      = cmap_name,
                vmin      = vmin,
                vmax      = vmax,
                markersize= 2,
                legend    = True,
                legend_kwds={"shrink": 0.7, "pad": 0.02,
                             "label": label.split("(")[0].strip()},
                alpha  = 0.85,
            )
            try:
                ctx.add_basemap(ax, source=ctx.providers.CartoDB.Positron,
                                zoom=10)
            except Exception:
                pass
            ax.set_title(proxy_name.replace("_", "\n"), fontsize=9)
            ax.set_axis_off()
        except Exception as e:
            ax.set_title(f"{proxy_name}\n(error)", fontsize=9)
            ax.axis("off")

    plt.tight_layout()
    out_path = Path(output_dir) / f"proxy_panel_{aoi_name}_{season_year}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved panel: {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def plot_proxy_maps(input_dir, output_dir, aoi_name="aoi",
                    season=None, proxies=None):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tifs = _find_tifs(input_dir)
    if season is not None:
        tifs = [t for t in tifs if str(season) in t.name]
        if not tifs:
            raise FileNotFoundError(
                f"No TIF for season {season} in {input_dir}")

    target_proxies = proxies or TREATMENT_BANDS
    print(f"\n[proxy_maps] Input  : {input_dir}")
    print(f"[proxy_maps] Output : {output_dir}")
    print(f"[proxy_maps] TIFs   : {len(tifs)}")
    print(f"[proxy_maps] Proxies: {target_proxies}\n")

    for tif_path in tifs:
        year_str = tif_path.stem.split("_")[-2]  # e.g. "2021" from ...2021_v1
        print(f"[proxy_maps] Season {year_str}: {tif_path.name}")

        # Individual proxy maps
        for proxy_name in target_proxies:
            try:
                band_da = _load_proxy_band(tif_path, proxy_name)
                _plot_proxy(band_da, proxy_name, year_str, output_dir, aoi_name)
            except Exception as e:
                print(f"  WARNING: {proxy_name} failed: {e}")

        # 5-panel summary
        try:
            _plot_proxy_panel(tif_path, year_str, output_dir, aoi_name)
        except Exception as e:
            print(f"  WARNING: panel failed: {e}")

    print(f"\n[proxy_maps] Done. All maps in: {output_dir.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Plot raw treatment proxy maps from GeoTIFF exports"
    )
    parser.add_argument("--input",  "-i", required=True,
                        help="Folder containing downloaded .tif files")
    parser.add_argument("--output", "-o", default="proxy_maps",
                        help="Output folder for PNG maps")
    parser.add_argument("--aoi",          default="aoi",
                        help="AOI name for file naming (e.g. paphos)")
    parser.add_argument("--season",       default=None, type=int,
                        help="Filter to one season year (e.g. 2021)")
    parser.add_argument("--proxies", nargs="+",
                        choices=TREATMENT_BANDS, default=None,
                        help="Subset of proxies to plot (default: all 5)")
    args = parser.parse_args()

    plot_proxy_maps(
        input_dir  = args.input,
        output_dir = args.output,
        aoi_name   = args.aoi,
        season     = args.season,
        proxies    = args.proxies,
    )
