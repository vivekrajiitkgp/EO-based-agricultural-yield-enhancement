"""
run_pipeline.py
---------------
Main entry point for the EO-Based Agricultural Causal ML Pipeline.

This is a generalised, transferable pipeline developed under the ENFIELD
fellowship framework. It is not restricted to Cyprus — any region with
Copernicus Sentinel-1/2 coverage can be analysed by supplying a different
AOI and resolution at the interactive prompt.

Executes the full GEE-based feature engineering pipeline in order:

    0. Interactive configuration prompt (AOI, resolution, GEE project)
    1. Initialise GEE
    2. Ingest all data sources (S2, S1, rainfall, soil)
    3. Fit harmonics model across all bands
    4. Build uniform grid at chosen resolution + spatial aggregation
    5. Build treatment proxies and outcome variables per season
    6. Assemble full covariate stack per season
    7. Submit export tasks (GEE asset + GCS GeoTIFF + grid CSV)
    8. Monitor tasks until completion

Run from the repository root:

    python run_pipeline.py

Optional CLI flags (override prompt defaults):
    --project   GEE project ID
    --season    Single season year (e.g. --season 2021)
    --no-asset  Skip GEE asset export
    --no-drive  Skip Google GCS GeoTIFF export
    --no-csv    Skip grid CSV export
    --dry-run   Build stacks, print inventory, do not submit export tasks
    --no-prompt Skip interactive prompt, use CLI flags only
"""

import argparse
import ee

from config import (
    SEASONS, AOI_PRESETS, EXPORT,
    START_DATE, END_DATE, EPSG,
    RuntimeConfig,
)

from ingest.sentinel2 import build_s2_collection
from ingest.sentinel1 import build_s1_collection
from ingest.rainfall  import build_rainfall_collection
from ingest.soil      import build_soil_stack

from harmonics import fit_harmonics
from grid      import build_grid_collection
from stack     import build_full_stack, print_band_inventory
from export    import export_season, monitor_tasks


# ---------------------------------------------------------------------------
# Resolution guidance table (shown in prompt)
# ---------------------------------------------------------------------------

RESOLUTION_GUIDE = """
  Resolution     Grid cells (Cyprus)   S2 pixels per cell   Recommended use
  ─────────────────────────────────────────────────────────────────────────
   10 m          ~90,000,000           1  (no aggregation)  Pixel-level QA only
   100 m          ~925,000             100                  Fine-scale research
   250 m          ~148,000             625                  Balanced (default)
   500 m           ~37,000             2,500                Standard DML input
   1000 m           ~9,250             10,000               Fast prototyping
  ─────────────────────────────────────────────────────────────────────────
  Note: cell counts scale with AOI size. For sub-regions (e.g. Paphos),
  cell counts are proportionally smaller.
"""


# ---------------------------------------------------------------------------
# Interactive configuration prompt
# ---------------------------------------------------------------------------

def prompt_user():
    """
    Interactively prompt the user for all runtime parameters.

    This pipeline is designed as a generalised framework transferable
    to any region with Copernicus coverage — not limited to Cyprus.
    The examples below illustrate study sites from the ENFIELD project,
    but any GEE-compatible AOI can be used.

    Returns
    -------
    RuntimeConfig
    """
    print("\n" + "="*65)
    print("  EO-Based Agricultural Causal ML Pipeline")
    print("  ENFIELD Fellowship — Transferable Framework")
    print("="*65)
    print("""
  This pipeline estimates causal effects of agricultural practices
  (irrigation, sowing date, cover cropping, fertilisation, rotation)
  on crop yield using Copernicus Sentinel-1/2 EO data and
  Double/Debiased Machine Learning (DML).

  Developed under the ENFIELD fellowship at ERATOSTHENES CoE.
  Transferable to any EU Member State or region with Copernicus
  coverage — simply supply a different AOI below.
""")

    # --- GEE project ---
    print("-"*65)
    gee_project = input(
        "  GEE project ID\n"
        "  (e.g. my-research-project, leave blank for default credentials): "
    ).strip() or None

    # Initialise GEE immediately so ee.Geometry calls work during AOI selection
    print("  Initialising GEE...")
    if gee_project:
        ee.Initialize(project=gee_project)
    else:
        ee.Initialize(project="enfield-eos")
    print("  GEE ready.\n")

    # --- AOI selection ---
    print("\n" + "-"*65)
    print("  Area of Interest (AOI)\n")
    print("  Example presets (ENFIELD Cyprus study sites):")
    for key, val in AOI_PRESETS.items():
        print(f"    [{key}]  {val['description']}")
    print("""
  These presets are examples only. You can also enter:
    - Any country name (looked up via FAO GAUL)
    - A custom bounding box [lon_min, lat_min, lon_max, lat_max]
    - 'custom_bbox' or 'custom_gaul' to enter coordinates manually

  The same pipeline runs unchanged over any Copernicus-covered region,
  consistent with the ENFIELD proposal's transferability objective.
""")

    aoi_input = input("  Enter preset key or country name: ").strip()

    if not aoi_input:
        print("  No AOI entered — defaulting to full Cyprus.")
        aoi_input = "cyprus_full"

    if aoi_input in AOI_PRESETS and AOI_PRESETS[aoi_input]["geometry"] is not None:
        aoi      = AOI_PRESETS[aoi_input]["geometry"]()
        aoi_name = aoi_input

    elif aoi_input == "custom_bbox":
        coords_str = input(
            "  Enter bounding box [lon_min, lat_min, lon_max, lat_max]\n"
            "  (e.g. 32.35, 34.68, 32.65, 34.85 for Paphos): "
        ).strip()
        coords   = [float(x) for x in coords_str.split(",")]
        aoi      = ee.Geometry.Rectangle(coords)
        aoi_name = input("  Short name for this AOI (used in file names): ").strip()

    elif aoi_input == "custom_gaul":
        country = input("  Enter country name exactly as in FAO GAUL: ").strip()
        aoi     = (ee.FeatureCollection("FAO/GAUL/2015/level0")
                     .filter(ee.Filter.eq("ADM0_NAME", country))
                     .geometry())
        aoi_name = country.lower().replace(" ", "_")

    else:
        # Treat input as a country name directly
        aoi = (ee.FeatureCollection("FAO/GAUL/2015/level0")
                 .filter(ee.Filter.eq("ADM0_NAME", aoi_input))
                 .geometry())
        aoi_name = aoi_input.lower().replace(" ", "_")

    # --- Spatial resolution ---
    print("\n" + "-"*65)
    print("  Spatial Resolution\n")
    print(RESOLUTION_GUIDE)

    while True:
        scale_str = input(
            "  Enter grid resolution in metres (10–1000)\n"
            "  [default: 500]: "
        ).strip() or "500"
        try:
            scale_m = int(scale_str)
            if 10 <= scale_m <= 1000:
                break
            print("  Please enter a value between 10 and 1000.")
        except ValueError:
            print("  Please enter a whole number.")

    # --- Time window ---
    print("\n" + "-"*65)
    start = input(
        f"  Analysis start date [default: {START_DATE}]: "
    ).strip() or START_DATE

    end = input(
        f"  Analysis end date   [default: {END_DATE}]: "
    ).strip() or END_DATE

    # --- ESA World Cereal mask ---
    print("\n" + "-"*65)
    cereal_input = input(
        "  Apply ESA World Cereal 10m mask?\n"
        "  Restricts analysis to cereal cropland pixels. [Y/n]: "
    ).strip().lower()
    use_cereal_mask = cereal_input != "n"

    # --- Export options ---
    print("\n" + "-"*65)
    dry_run_input = input(
        "  Dry run? Builds stack and prints inventory without\n"
        "  submitting export tasks. [y/N]: "
    ).strip().lower()
    dry_run = dry_run_input == "y"

    # --- Summary ---
    print("\n" + "="*65)
    print("  Configuration summary")
    print("="*65)
    print(f"  AOI            : {aoi_name}")
    print(f"  Resolution     : {scale_m} m")
    print(f"  Date range     : {start}  →  {end}")
    print(f"  Cereal mask    : {'yes' if use_cereal_mask else 'no'}")
    print(f"  Dry run        : {'yes' if dry_run else 'no'}")
    print(f"  GEE project    : {gee_project or '(default credentials)'}")
    print("="*65)

    confirm = input("\n  Proceed? [Y/n]: ").strip().lower()
    if confirm == "n":
        print("  Aborted by user.")
        import sys; sys.exit(0)

    return RuntimeConfig(
        aoi             = aoi,
        aoi_name        = aoi_name,
        scale_m         = scale_m,
        gee_project     = gee_project,
        start_date      = start,
        end_date        = end,
        use_cereal_mask = use_cereal_mask,
        dry_run         = dry_run,
    )


# ---------------------------------------------------------------------------
# Argument parsing (CLI overrides for non-interactive use)
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="EO-Based Agricultural Causal ML Pipeline (ENFIELD)"
    )
    parser.add_argument("--project",   type=str,  default=None)
    parser.add_argument("--season",    type=int,  default=None)
    parser.add_argument("--no-asset",  action="store_true")
    parser.add_argument("--no-drive",   action="store_true")
    parser.add_argument("--no-csv",     action="store_true")
    parser.add_argument("--dry-run",    action="store_true")
    parser.add_argument("--no-prompt",  action="store_true",
                        help="Skip interactive prompt. Use with --aoi and --resolution.")
    parser.add_argument("--aoi",
                        type=str, default="paphos",
                        help="AOI preset key or country name (default: paphos). "
                             "Used with --no-prompt.")
    parser.add_argument("--resolution",
                        type=int, default=500,
                        help="Grid resolution in metres 10-1000 (default: 500). "
                             "Used with --no-prompt.")
    parser.add_argument("--no-cereal-mask",
                        action="store_true",
                        help="Skip ESA World Cereal mask. Used with --no-prompt.")
    parser.add_argument("--key-file",
                        type=str, default=None,
                        help="Path to GCP service account JSON key file. "
                             "Enables fully headless auth on clusters where "
                             "browser-based OAuth2 is not available. "
                             "e.g. --key-file /path/to/service-account.json")
    parser.add_argument("--bbox",
                        type=str, default=None,
                        help="Custom bounding box as lon_min,lat_min,lon_max,lat_max. "
                             "Used with --no-prompt to define a sub-national AOI "
                             "without a GAUL entry. e.g. --bbox 14.93,39.79,18.52,41.91 "
                             "for Puglia, Italy. Requires --aoi-name to set the folder name.")
    parser.add_argument("--aoi-name",
                        type=str, default=None,
                        help="AOI folder name when using --bbox. "
                             "e.g. --aoi-name puglia_italy")
    return parser.parse_args()


def build_runtime_config(args):
    """
    Build RuntimeConfig either from interactive prompt or CLI args.
    """
    if args.no_prompt:
        # Initialise GEE first — must happen before any ee.Geometry calls
        print("  Initialising GEE...")
        if args.key_file:
            import json
            with open(args.key_file) as f:
                key_data = json.load(f)
            sa_email = key_data["client_email"]
            credentials = ee.ServiceAccountCredentials(
                email    = sa_email,
                key_file = args.key_file,
            )
            ee.Initialize(
                credentials = credentials,
                project     = args.project or "enfield-eos",
            )
            print(f"  GEE ready (service account: {sa_email})")
        else:
            ee.Initialize(project=args.project or "enfield-eos")
            print("  GEE ready.")

        # Resolve AOI geometry now that EE is initialised
        if args.bbox:
            coords = [float(x) for x in args.bbox.split(",")]
            lon_min, lat_min, lon_max, lat_max = coords
            aoi      = ee.Geometry.Rectangle([lon_min, lat_min, lon_max, lat_max])
            aoi_name = (args.aoi_name or "custom_bbox").lower().replace(" ", "_")
        elif args.aoi in AOI_PRESETS and AOI_PRESETS[args.aoi]["geometry"] is not None:
            aoi      = AOI_PRESETS[args.aoi]["geometry"]()
            aoi_name = args.aoi
        else:
            aoi = (ee.FeatureCollection("FAO/GAUL/2015/level0")
                     .filter(ee.Filter.eq("ADM0_NAME", args.aoi))
                     .geometry())
            aoi_name = args.aoi.lower().replace(" ", "_")

        print(f"\n[config] Non-interactive mode")
        print(f"  AOI        : {aoi_name}")
        print(f"  Resolution : {args.resolution} m")
        print(f"  Cereal mask: {'no' if args.no_cereal_mask else 'yes'}")

        return RuntimeConfig(
            aoi             = aoi,
            aoi_name        = aoi_name,
            scale_m         = args.resolution,
            gee_project     = args.project,
            start_date      = START_DATE,
            end_date        = END_DATE,
            use_cereal_mask = not args.no_cereal_mask,
            export_asset    = not args.no_asset,
            export_drive    = not args.no_drive,
            export_csv      = not args.no_csv,
            dry_run         = args.dry_run,
        )
    return prompt_user()


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------

def stage_ingest(cfg):
    print("\n[1/6] Ingesting data sources...")
    s2       = build_s2_collection(aoi=cfg.aoi, start=cfg.start_date,
                                   end=cfg.end_date)
    s1       = build_s1_collection(aoi=cfg.aoi, start=cfg.start_date,
                                   end=cfg.end_date)
    rainfall = build_rainfall_collection(aoi=cfg.aoi, start=cfg.start_date,
                                         end=cfg.end_date)
    soil     = build_soil_stack(aoi=cfg.aoi)
    print("      S2, S1, rainfall, soil collections built.")
    return s2, s1, rainfall, soil


def stage_harmonics(s2, s1, cfg):
    print("\n[2/6] Fitting harmonics model...")

    # Fit S2 optical indices and S1 SAR bands separately —
    # merging them into one collection causes band-not-found errors
    # because S2 images lack VV/VH and S1 images lack NDVI/EVI etc.
    coef_s2 = fit_harmonics(
        s2, bands=["NDVI", "EVI", "NDWI", "LSWI"], aoi=cfg.aoi
    )
    coef_s1 = fit_harmonics(
        s1, bands=["VV", "VH", "VV_VH_ratio"], aoi=cfg.aoi
    )

    # Concatenate both coefficient images into one multi-band image
    coef = coef_s2.addBands(coef_s1)

    print("      Harmonic coefficients image built.")
    return coef


def stage_grid(s2, s1, rainfall, cfg):
    print(f"\n[3/6] Building {cfg.scale_m}m grid and aggregating pixels...")
    grid_img = build_grid_collection(
        s2=s2, s1=s1, rainfall=rainfall,
        aoi=cfg.aoi, scale_m=cfg.scale_m,
        apply_cereal_mask=cfg.use_cereal_mask,
    )
    print(f"      Grid aggregation complete at {cfg.scale_m}m resolution.")
    return grid_img


def stage_stack(s2, s1, rainfall, soil, coef, cfg, season_year):
    print(f"\n[4/6] Building covariate stack — season {season_year}...")
    stack = build_full_stack(
        s2=s2, s1=s1, rainfall=rainfall,
        coef_img=coef, soil_img=soil,
        season_year=season_year, aoi=cfg.aoi,
        scale_m=cfg.scale_m,
    )
    if cfg.use_cereal_mask:
        from grid import _cereal_mask
        stack = stack.updateMask(_cereal_mask(cfg.aoi))
        print("      WorldCereal mask applied.")
    else:
        print("      No cropland mask applied.")
    print_band_inventory(stack)
    return stack


def stage_export(stack, cfg, season_year):
    if cfg.dry_run:
        print(f"\n[dry-run] Skipping export for season {season_year}.")
        return []
    print(f"\n[5/6] Submitting export tasks — season {season_year}...")

    # Format export folder names with aoi_name
    drive_folder = EXPORT["drive_folder"].format(aoi_name=cfg.aoi_name)

    tasks = export_season(
        stack_img    = stack,
        parcel_fc    = None,
        season_year  = season_year,
        aoi          = cfg.aoi,
        drive_folder = drive_folder,
        aoi_name     = cfg.aoi_name,
        scale        = cfg.scale_m,
        export_asset = cfg.export_asset,
        export_drive = cfg.export_drive,
        export_csv   = cfg.export_csv,
    )
    return tasks


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    # --- Interactive configuration ---
    cfg = build_runtime_config(args)

    # --- GEE already initialised inside build_runtime_config for --no-prompt mode.
    # For interactive mode it was initialised inside prompt_user().

    # --- Seasons to process ---
    seasons_to_run = [args.season] if args.season else list(SEASONS.keys())
    print(f"\n      Seasons : {seasons_to_run}")

    # --- Shared stages (run once across all seasons) ---
    s2, s1, rainfall, soil = stage_ingest(cfg)
    coef                   = stage_harmonics(s2, s1, cfg)

    # --- Per-season stages ---
    all_tasks = []
    for season_year in seasons_to_run:
        print(f"\n{'='*55}")
        print(f"  Season {season_year}  |  AOI: {cfg.aoi_name}  |  {cfg.scale_m}m")
        print(f"{'='*55}")
        stack = stage_stack(s2, s1, rainfall, soil, coef, cfg, season_year)
        tasks = stage_export(stack, cfg, season_year)
        all_tasks.extend(tasks)

    # --- Monitor ---
    if all_tasks:
        print(f"\n[6/6] Monitoring {len(all_tasks)} export task(s)...")
        monitor_tasks(all_tasks)
    else:
        print("\n      No export tasks submitted.")

    print("\n[done] Pipeline complete.")

    # --- Auto-download from GCS ---
    if not cfg.dry_run and cfg.export_drive:
        import subprocess, sys
        print(f"\n[download] Starting automatic export download...")
        print(f"           AOI: {cfg.aoi_name}  |  resolution: {cfg.scale_m}m")
        cmd = [
            sys.executable, "download_exports.py",
            "--aoi",        cfg.aoi_name,
            "--resolution", str(cfg.scale_m),
        ]
        if args.key_file:
            cmd += ["--key-file", args.key_file]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
