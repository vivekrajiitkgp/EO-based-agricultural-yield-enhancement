"""
dml/pubmaps.py
--------------
Publication-quality CATE renderer used by produce_all_maps().

Single-panel figure:
  * continuous raster (imshow) built from the CATE GeoTIFF grid
  * land/sea burnt onto the data grid: deep-blue sea (#9ecae1), grey no-data,
    so the coastline sits on pixel edges instead of being a vector overlay
  * narrow one-pixel rasterisation stripes filled by nearest neighbour
  * robust 2-98 percentile colour; zero-centred diverging only when the data
    genuinely straddles zero, otherwise sequential
  * lat/lon ticks, metric scale bar
  * island/country inset auto-placed in the emptiest corner, AOI as a red box
  * "No estimate*" key placed outside (below) the map by default
  * high-resolution GSHHG shoreline fetched from the SOEST mirror and cached
    (cartopy's own GSHHS URLs 404), Natural-Earth fallback if unavailable

Country for the inset is inferred from the AOI centroid, or forced via the
country= argument (config.MAP_COUNTRY).
"""

import sys
import pathlib
import urllib.request
import zipfile

import numpy as np

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "DejaVu Sans"
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import TwoSlopeNorm, Normalize, to_rgba
from matplotlib.patches import Rectangle

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from cartopy.io.shapereader import Reader
    from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
    import shapely.geometry as sgeom
    from rasterio.features import rasterize
    from rasterio.transform import from_bounds
    HAS_GEO = True
except ImportError:
    HAS_GEO = False

try:
    from scipy.ndimage import distance_transform_edt
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
DIVERGING_CMAP  = "RdYlGn"
SEQUENTIAL_CMAP = "viridis"
SEA_BLUE    = "#9ecae1"
NODATA_GREY = "#d9d9d9"

SUGGESTED_CAPTION = "* Outside the WorldCereal cereal mask, or no valid observations."

# Inset framing per country (lon_min, lon_max, lat_min, lat_max)
COUNTRY_VIEW = {
    "cyprus":   (31.9, 35.0, 34.4, 35.9),
    "italy":    (6.0, 19.5, 36.0, 47.5),
    "greece":   (19.0, 29.5, 34.5, 42.2),
    "spain":    (-9.8, 4.6, 35.8, 44.0),
    "portugal": (-9.7, -6.1, 36.9, 42.2),
    "france":   (-5.3, 9.7, 41.2, 51.2),
    "tunisia":  (7.5, 11.6, 30.2, 37.6),
    "morocco":  (-13.3, -0.9, 27.6, 36.0),
    "turkey":   (25.6, 44.9, 35.8, 42.2),
    "croatia":  (13.4, 19.5, 42.3, 46.6),
}

# Rough country centroids for auto-inference from AOI centre
_COUNTRY_CENTROID = {
    "cyprus": (33.4, 35.1), "italy": (12.6, 42.5), "greece": (23.8, 39.0),
    "spain": (-3.7, 40.3), "portugal": (-8.0, 39.5), "france": (2.5, 46.5),
    "tunisia": (9.5, 34.0), "morocco": (-7.0, 31.8), "turkey": (35.0, 39.0),
    "croatia": (16.4, 45.1),
}

GSHHG_URL   = "https://www.soest.hawaii.edu/pwessel/gshhg/gshhg-shp-2.3.7.zip"
GSHHG_CACHE = pathlib.Path.home() / ".cache" / "gshhg"
SCALE_CODE  = {"full": "f", "high": "h", "intermediate": "i", "low": "l", "coarse": "c"}

CORNERS = ["ul", "ur", "ll", "lr"]
CORNER_LEGEND_LOC = {"ul": "upper left", "ur": "upper right",
                     "ll": "lower left", "lr": "lower right"}


def infer_country(lon_c, lat_c):
    """Nearest known country centroid to the AOI centre."""
    best, bestd = "cyprus", 1e9
    for name, (clon, clat) in _COUNTRY_CENTROID.items():
        d = (clon - lon_c) ** 2 + (clat - lat_c) ** 2
        if d < bestd:
            best, bestd = name, d
    return best


# ---------------------------------------------------------------------------
# Coastline (GSHHG via SOEST mirror, cached; Natural Earth fallback)
# ---------------------------------------------------------------------------
def _ensure_gshhg():
    shp_root = GSHHG_CACHE / "GSHHS_shp"
    if shp_root.is_dir():
        return shp_root
    GSHHG_CACHE.mkdir(parents=True, exist_ok=True)
    zip_path = GSHHG_CACHE / "gshhg-shp-2.3.7.zip"
    if not zip_path.exists():
        print(f"    [pubmaps] fetching GSHHG shoreline (one time) ...")
        urllib.request.urlretrieve(GSHHG_URL, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(GSHHG_CACHE)
    return shp_root


def _load_coast(extent, scale="full"):
    lon_min, lon_max, lat_min, lat_max = extent
    pad = 0.5
    box = sgeom.box(lon_min - pad, lat_min - pad, lon_max + pad, lat_max + pad)

    def _clip(path):
        return [g for g in Reader(str(path)).geometries() if g.intersects(box)]

    try:
        root = _ensure_gshhg()
        code = SCALE_CODE[scale]
        land = _clip(root / code / f"GSHHS_{code}_L1.shp")
        lake_shp = root / code / f"GSHHS_{code}_L2.shp"
        lakes = _clip(lake_shp) if lake_shp.exists() else []
        return land, lakes
    except Exception as exc:
        print(f"    [pubmaps] GSHHG unavailable ({exc}); using Natural Earth 10m.")
        ne = cfeature.NaturalEarthFeature("physical", "land", "10m")
        return [g for g in ne.geometries() if g.intersects(box)], []


# ---------------------------------------------------------------------------
# Grid helpers
# ---------------------------------------------------------------------------
def _gdf_to_grid(gdf, value_col, scale_m):
    """Rasterise gdf points (lon/lat) onto a regular grid; return (grid, extent, transform)."""
    lon = gdf["longitude"].values
    lat = gdf["latitude"].values
    val = gdf[value_col].values

    from dml._raster import points_to_grid
    grid, (lon_min, lat_min, lon_max, lat_max), n_rows, n_cols = \
        points_to_grid(lon, lat, val, scale_m)

    extent = (lon_min, lon_max, lat_min, lat_max)
    transform = from_bounds(lon_min, lat_min, lon_max, lat_max, n_cols, n_rows)
    return grid, extent, transform


def _fill_gaps(arr, max_px=1.5):
    if max_px <= 0 or not HAS_SCIPY:
        return arr
    nan = np.isnan(arr)
    if not nan.any() or nan.all():
        return arr
    dist, (ri, ci) = distance_transform_edt(nan, return_indices=True)
    out = arr.copy()
    fill = nan & (dist <= max_px)
    out[fill] = arr[ri[fill], ci[fill]]
    return out


def _land_sea_bg(shape, transform, land_geoms, lake_geoms):
    if not land_geoms:
        land = np.ones(shape, dtype="uint8")
    else:
        land = rasterize(((g, 1) for g in land_geoms), out_shape=shape,
                         transform=transform, fill=0, dtype="uint8", all_touched=True)
        if lake_geoms:
            lake = rasterize(((g, 1) for g in lake_geoms), out_shape=shape,
                             transform=transform, fill=0, dtype="uint8", all_touched=True)
            land = np.where(lake == 1, 0, land).astype("uint8")
    bg = np.empty(shape + (4,), dtype=float)
    bg[...] = to_rgba(SEA_BLUE)
    bg[land == 1] = to_rgba(NODATA_GREY)
    return bg


def _build_norm(values, cmap_override=None):
    lo = float(np.percentile(values, 2))
    hi = float(np.percentile(values, 98))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(values.min()), float(values.max())
        if hi <= lo:
            hi = lo + 1e-6
    straddles = (lo < 0 < hi
                 and float((values < 0).mean()) >= 0.05
                 and float((values > 0).mean()) >= 0.05)
    if straddles:
        return TwoSlopeNorm(vmin=lo, vcenter=0.0, vmax=hi), (cmap_override or DIVERGING_CMAP)
    return Normalize(vmin=lo, vmax=hi), (cmap_override or SEQUENTIAL_CMAP)


# ---------------------------------------------------------------------------
# Corner scoring for inset + legend placement
# ---------------------------------------------------------------------------
def _corner_cover(arr, corner, frac=0.34):
    ny, nx = arr.shape
    by, bx = max(1, int(ny * frac)), max(1, int(nx * frac))
    rows = slice(0, by) if corner in ("ul", "ur") else slice(ny - by, ny)
    cols = slice(0, bx) if corner in ("ul", "ll") else slice(nx - bx, nx)
    block = arr[rows, cols]
    return float(np.isfinite(block).mean()) if block.size else 1.0


def _pick_inset_corner(arr):
    usable = [c for c in CORNERS if c != "lr"]   # keep lr for the scale bar
    return min(usable, key=lambda c: _corner_cover(arr, c))


# ---------------------------------------------------------------------------
# Furniture
# ---------------------------------------------------------------------------
def _style_axes(ax, extent, n=4):
    lo0, lo1, la0, la1 = extent
    ax.set_xticks(np.linspace(lo0, lo1, n), crs=ccrs.PlateCarree())
    ax.set_yticks(np.linspace(la0, la1, n), crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(LongitudeFormatter(number_format=".2f"))
    ax.yaxis.set_major_formatter(LatitudeFormatter(number_format=".2f"))
    ax.tick_params(axis="both", labelsize=9, length=3.5, width=0.6)
    try:
        ax.spines["geo"].set_linewidth(0.8)
    except Exception:
        pass


def _scale_bar(ax, extent, length_km=5, pad=0.06):
    lo0, lo1, la0, la1 = extent
    lat_mid = 0.5 * (la0 + la1)
    bar = length_km / (111.320 * np.cos(np.radians(lat_mid)))
    sx, sy = lo1 - lo0, la1 - la0
    x0 = lo1 - pad * sx - bar
    y0 = la0 + pad * sy
    h = 0.011 * sy
    ax.add_patch(Rectangle((x0, y0), bar, h, facecolor="black", edgecolor="black",
                           zorder=7, transform=ccrs.PlateCarree()))
    ax.text(x0 + bar / 2, y0 + 1.7 * h, f"{length_km:g} km", ha="center",
            va="bottom", fontsize=9, zorder=8, transform=ccrs.PlateCarree(),
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=1.5))


def _legend(ax, outside=True, loc="lower left"):
    patch = mpatches.Patch(facecolor=NODATA_GREY, edgecolor="#8c8c8c",
                           linewidth=0.6, label="No estimate*")
    kw = dict(handles=[patch], fontsize=9, framealpha=0.9, borderpad=0.6, handlelength=1.8)
    if outside:
        leg = ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.10),
                        borderaxespad=0.0, **kw)
    else:
        leg = ax.legend(loc=loc, **kw)
    leg.set_zorder(9)


def _inset(fig, ax, extent, country, corner):
    view = COUNTRY_VIEW.get(country.lower())
    if view is None:
        return
    lo0, lo1, la0, la1 = extent
    pos = ax.get_position()
    w, h = 0.32 * pos.width, 0.32 * pos.height
    mx, my = 0.015 * pos.width, 0.020 * pos.height
    x = pos.x0 + mx if corner in ("ul", "ll") else pos.x1 - w - mx
    y = pos.y1 - h - my if corner in ("ul", "ur") else pos.y0 + my
    axin = fig.add_axes([x, y, w, h], projection=ccrs.PlateCarree())
    axin.set_extent(view, crs=ccrs.PlateCarree())
    axin.add_feature(cfeature.OCEAN.with_scale("10m"), facecolor=SEA_BLUE)
    axin.add_feature(cfeature.LAND.with_scale("10m"), facecolor=NODATA_GREY)
    axin.add_feature(cfeature.COASTLINE.with_scale("10m"), linewidth=0.5, edgecolor="#555555")
    axin.add_patch(Rectangle((lo0, la0), lo1 - lo0, la1 - la0, linewidth=1.3,
                             edgecolor="#d1462f", facecolor="none", zorder=5,
                             transform=ccrs.PlateCarree()))
    try:
        axin.spines["geo"].set_linewidth(0.8)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def render_cate_publication(gdf, treatment, outcome, output_path,
                            scale_m=1000, country=None, scale_km=5,
                            coast_scale="full", fill_px=1.5,
                            legend_outside=True, inset_corner="auto",
                            dpi=300):
    """
    Render a single-panel publication CATE map from a build_geodataframe() gdf.
    Returns True on success, False if the geo stack is unavailable (caller
    should then fall back to plot_cate_map).
    """
    if not HAS_GEO:
        return False

    grid, extent, transform = _gdf_to_grid(gdf, "cate", scale_m)
    grid = _fill_gaps(grid, fill_px)
    good = grid[np.isfinite(grid)]
    if good.size == 0:
        return False

    lo0, lo1, la0, la1 = extent
    if country is None:
        country = infer_country(0.5 * (lo0 + lo1), 0.5 * (la0 + la1))

    norm, cmap = _build_norm(good)
    land_geoms, lake_geoms = _load_coast(extent, coast_scale)
    bg = _land_sea_bg(grid.shape, transform, land_geoms, lake_geoms)

    corner = _pick_inset_corner(grid) if inset_corner == "auto" else inset_corner

    fig, ax = plt.subplots(1, 1, figsize=(9.5, 7.0),
                           subplot_kw={"projection": ccrs.PlateCarree()})
    ax.set_extent([lo0, lo1, la0, la1], crs=ccrs.PlateCarree())
    ax.set_facecolor(SEA_BLUE)
    ax.imshow(bg, extent=extent, origin="upper", interpolation="nearest",
              transform=ccrs.PlateCarree(), zorder=0)
    im = ax.imshow(np.ma.masked_invalid(grid), extent=extent, origin="upper",
                   cmap=cmap, norm=norm, interpolation="nearest",
                   transform=ccrs.PlateCarree(), zorder=2)

    cb = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.02)
    cb.set_label("CATE (effect units)", fontsize=10)
    cb.ax.tick_params(labelsize=9)

    ax.set_title(f"Conditional effect: {treatment.replace('_',' ')} "
                 f"\u2192 {outcome.replace('_',' ')}", fontsize=11, pad=8)
    _style_axes(ax, extent)
    _scale_bar(ax, extent, length_km=scale_km)
    _legend(ax, outside=legend_outside)
    _inset(fig, ax, extent, country, corner)

    fig.savefig(output_path, dpi=dpi, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return True
