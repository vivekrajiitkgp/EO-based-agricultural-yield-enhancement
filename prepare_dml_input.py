"""
prepare_dml_input.py
--------------------
Bridge between the GEE export stage and the DML fitting stage.

Loads the exported multi-band GeoTIFF stack(s) from Google Drive,
flattens each raster to a tabular format (one row per valid grid cell,
one column per band), names columns to match dml/data.py expectations,
and saves a combined CSV ready for DML fitting.

Workflow:
    GeoTIFF (61 bands, raster)
        ↓  rioxarray
    xarray Dataset (bands × rows × cols)
        ↓  stack + dropna
    pd.DataFrame (n_cells × 61 columns)
        ↓  rename + add season_year
    CSV → dml/data.py

Usage:
    # Single season
    python prepare_dml_input.py \
        --input ~/Downloads/agri_causal_paphos/cyprus_agri_stack_2021_v1.tif \
        --output dml_inputs/paphos_2021.csv \
        --season 2021

    # All seasons merged into one CSV
    python prepare_dml_input.py \
        --input ~/Downloads/agri_causal_paphos/ \
        --output dml_inputs/paphos_all_seasons.csv \
        --merge
"""

import argparse
import numpy as np
import pandas as pd
import rioxarray as rxr
import xarray as xr
from pathlib import Path


# ---------------------------------------------------------------------------
# Band name definitions
# Must match the order bands were stacked in stack.py / build_full_stack()
# ---------------------------------------------------------------------------

# Harmonics: 7 bands × 6 coefficients = 42
HARMONIC_BANDS = []
for band in ["NDVI", "EVI", "NDWI", "LSWI", "VV", "VH", "VV_VH_ratio"]:
    for coef in ["c0", "c1", "cos1", "sin1", "cos2", "sin2"]:
        HARMONIC_BANDS.append(f"{band}_{coef}")

# Treatment proxies
TREATMENT_BANDS = [
    "irrigation_proxy",
    "sowing_doy",
    "cover_crop_proxy",
    "fertilisation_proxy",
    "rotation_proxy",
]

# Outcome variables
OUTCOME_BANDS = [
    "peak_evi",
    "ndvi_integral",
    "greenup_rate",
]

# Soil properties
SOIL_BANDS = ["bdod", "cec", "clay", "sand", "soc", "phh2o"]

# Terrain
TERRAIN_BANDS = ["elevation", "slope", "aspect"]

# Spatial coordinates
COORD_BANDS = ["longitude", "latitude"]

# Full ordered band list — must match stack.py output order exactly
ALL_BANDS = (HARMONIC_BANDS + TREATMENT_BANDS + OUTCOME_BANDS +
             SOIL_BANDS + TERRAIN_BANDS + COORD_BANDS)

EXPECTED_N_BANDS = len(ALL_BANDS)   # 61


# ---------------------------------------------------------------------------
# Single GeoTIFF loader
# ---------------------------------------------------------------------------

def load_geotiff(tif_path, season_year=None, verbose=True):
    """
    Load a single exported GeoTIFF stack and convert to a DataFrame.

    Parameters
    ----------
    tif_path : str or Path
        Path to the exported GeoTIFF.
    season_year : int, optional
        Growing season year to add as a column.
    verbose : bool

    Returns
    -------
    pd.DataFrame
        One row per valid (non-NaN) grid cell.
        Columns: all band names + season_year.
    """
    tif_path = Path(tif_path)
    if verbose:
        print(f"[prepare] Loading: {tif_path.name}")

    # Load with rioxarray — returns DataArray (bands × rows × cols)
    da = rxr.open_rasterio(tif_path, masked=True)

    n_bands = da.shape[0]
    if verbose:
        print(f"          Bands : {n_bands}  (expected {EXPECTED_N_BANDS})")
        print(f"          Shape : {da.shape}")

    # Assign band names
    if n_bands == EXPECTED_N_BANDS:
        band_names = ALL_BANDS
    else:
        # Fallback: use generic band_1, band_2, ... names
        band_names = [f"band_{i+1}" for i in range(n_bands)]
        print(f"[prepare] Warning: got {n_bands} bands, expected "
              f"{EXPECTED_N_BANDS}. Using generic names.")

    da = da.assign_coords(band=band_names)

    # Convert to Dataset (one variable per band)
    ds = da.to_dataset(dim="band")

    # Stack spatial dimensions into a single 'cell' dimension
    ds_flat = ds.stack(cell=("y", "x"))

    # Convert to DataFrame
    df = ds_flat.to_dataframe().reset_index()

    # Drop rows where ALL band values are NaN (masked/nodata cells)
    band_cols = [c for c in df.columns if c in band_names]
    df = df.dropna(subset=band_cols, how="all")

    # Drop rows where ANY core band is NaN
    core_bands = ["longitude", "latitude"] + OUTCOME_BANDS[:1]
    core_present = [c for c in core_bands if c in df.columns]
    if core_present:
        df = df.dropna(subset=core_present)

    # Keep only band columns + spatial index
    keep_cols = [c for c in df.columns if c in band_names or c in ("x", "y")]
    df = df[keep_cols].copy()

    # Rename spatial index columns for clarity
    df = df.rename(columns={"x": "pixel_x", "y": "pixel_y"})

    # Add season year
    if season_year is not None:
        df["season_year"] = season_year
    elif "sowing_doy" in df.columns:
        # Try to infer from filename
        try:
            year = int(tif_path.stem.split("_")[4])
            df["season_year"] = year
            if verbose:
                print(f"          Season inferred from filename: {year}")
        except Exception:
            pass

    if verbose:
        print(f"          Valid cells: {len(df):,}")

    return df


# ---------------------------------------------------------------------------
# Multi-season merger
# ---------------------------------------------------------------------------

def load_all_geotiffs(input_dir, season_map=None, verbose=True):
    """
    Load all GeoTIFF files in a directory and merge into one DataFrame.

    Parameters
    ----------
    input_dir : str or Path
        Directory containing exported GeoTIFF files.
    season_map : dict, optional
        {filename_stem: season_year} mapping.
        If None, season year is inferred from filename.
    verbose : bool

    Returns
    -------
    pd.DataFrame
        Combined DataFrame across all seasons.
    """
    input_dir = Path(input_dir)
    tif_files = sorted(input_dir.glob("*.tif"))

    if not tif_files:
        raise FileNotFoundError(f"No .tif files found in {input_dir}")

    if verbose:
        print(f"[prepare] Found {len(tif_files)} GeoTIFF file(s):")
        for f in tif_files:
            print(f"          {f.name}")

    dfs = []
    for tif_path in tif_files:
        season_year = None
        if season_map and tif_path.stem in season_map:
            season_year = season_map[tif_path.stem]
        else:
            # Infer from filename: <aoi>_agri_stack_<year>_v<n>[-tile]
            import re
            m = re.search(r"_(\d{4})_v\d+", tif_path.stem)
            if m:
                season_year = int(m.group(1))
            elif verbose:
                print(f"[prepare] WARNING: no season year in {tif_path.name}")

        df = load_geotiff(tif_path, season_year=season_year, verbose=verbose)
        dfs.append(df)

    combined = pd.concat(dfs, ignore_index=True)

    if verbose:
        print(f"\n[prepare] Combined: {len(combined):,} cells across "
              f"{len(dfs)} season(s)")

    return combined


# ---------------------------------------------------------------------------
# Quality check
# ---------------------------------------------------------------------------

def check_output(df, verbose=True):
    """Basic quality check on the prepared DataFrame."""
    if verbose:
        print(f"\n[prepare] Output shape : {df.shape}")
        print(f"          Columns      : {list(df.columns)[:8]} ...")

    miss = df.isnull().mean()
    high_miss = miss[miss > 0.1]
    if not high_miss.empty and verbose:
        print(f"[prepare] High missingness (>10%):")
        for col, frac in high_miss.items():
            print(f"          {col:35s} {frac:.1%}")

    if "longitude" in df.columns and "latitude" in df.columns:
        if verbose:
            print(f"          Lon range : [{df['longitude'].min():.3f}, "
                  f"{df['longitude'].max():.3f}]")
            print(f"          Lat range : [{df['latitude'].min():.3f}, "
                  f"{df['latitude'].max():.3f}]")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def prepare_dml_input(
    input_path,
    output_path,
    season_year=None,
    merge=False,
    verbose=True,
):
    """
    Full pipeline: load GeoTIFF(s) → flatten → save CSV.

    Parameters
    ----------
    input_path : str or Path
        Path to a single .tif file or a directory of .tif files.
    output_path : str or Path
        Output CSV path.
    season_year : int, optional
        Season year (for single-file input).
    merge : bool
        If True and input_path is a directory, merge all seasons.
    verbose : bool
    """
    input_path  = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if input_path.is_dir() and merge:
        df = load_all_geotiffs(input_path, verbose=verbose)
    elif input_path.is_dir():
        raise ValueError(
            "input_path is a directory. Use --merge to combine all seasons, "
            "or point to a single .tif file."
        )
    else:
        df = load_geotiff(input_path, season_year=season_year, verbose=verbose)

    check_output(df, verbose=verbose)

    df.to_csv(output_path, index=False)
    print(f"\n[prepare] CSV saved: {output_path}")
    print(f"          Rows : {len(df):,}  |  Cols : {df.shape[1]}")
    print(f"\n  Ready for: python -m dml.data {output_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert exported GeoTIFF stacks to DML-ready CSV"
    )
    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Path to a single .tif file or directory of .tif files",
    )
    parser.add_argument(
        "--output", "-o",
        default="dml_inputs/paphos_stack.csv",
        help="Output CSV path (default: dml_inputs/paphos_stack.csv)",
    )
    parser.add_argument(
        "--season",
        type=int,
        default=None,
        help="Season year for single-file input (e.g. 2021)",
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Merge all .tif files in the input directory",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress output",
    )

    args = parser.parse_args()

    prepare_dml_input(
        input_path   = args.input,
        output_path  = args.output,
        season_year  = args.season,
        merge        = args.merge,
        verbose      = not args.quiet,
    )
