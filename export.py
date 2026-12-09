"""
export.py
---------
Export utilities for the Cyprus Agricultural Causal ML Pipeline.

Handles two export targets per season:

    GeoTIFF raster stack: full covariate stack as a multi-band GeoTIFF
                            exported to Google Cloud Storage or GEE asset
                            Used for spatial visualisation, QA, and
                            ATE/CATE map production after DML fitting

    CSV parcel table: covariate stack sampled at LPIS parcel
                            centroids, exported as a CSV to Google Drive
                            Primary input for Python-side DML fitting
                            in scikit-learn / EconML

Both exports are submitted as GEE Tasks (asynchronous server-side jobs).
The module provides helpers to submit, monitor, and verify tasks.

Export naming convention:
    cyprus_agri_{layer}_{season_year}_v{version}
    e.g. cyprus_agri_stack_2021_v1, cyprus_agri_parcels_2021_v1

Usage:
    import ee
    from export import export_season

    ee.Initialize(project="enfield-eos")
    tasks = export_season(stack_img, season_year=2021)
    monitor_tasks(tasks)
"""

import ee
import time
import os
from config import EXPORT, SEASONS, EPSG


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PIPELINE_VERSION = "1"

# Tile scale for large exports: reduces memory pressure in GEE
EXPORT_TILE_SCALE = 4
GCS_BUCKET = os.environ.get("AGRI_GCS_BUCKET", "enfield-eos-agri-exports")


# ---------------------------------------------------------------------------
# Naming helpers
# ---------------------------------------------------------------------------

def _slug(aoi_name):
    """Filesystem-safe AOI slug for export names. Defaults to 'cyprus' for
    backward compatibility with the original Cyprus exports when no AOI is
    supplied (aoi_name=='agri' is the old placeholder default)."""
    if not aoi_name or aoi_name == "agri":
        return "cyprus"
    return str(aoi_name).lower().replace(" ", "_").replace("/", "_")

def _asset_name(layer, season_year, aoi_name="agri", version=None):
    return f"{_slug(aoi_name)}_agri_{layer}_{season_year}_v{version or PIPELINE_VERSION}"

def _file_name(layer, season_year, aoi_name="agri", version=None):
    # v1 (legacy) exports keep the original name ..._v1; pipeline v2 writes
    # ..._v2, so the two layouts can never be mixed by prepare_dml_input.py.
    return f"{_slug(aoi_name)}_agri_{layer}_{season_year}_v{version or PIPELINE_VERSION}"


# ---------------------------------------------------------------------------
# GeoTIFF raster export
# ---------------------------------------------------------------------------

def export_stack_to_gcs(stack_img, season_year, aoi=None,
                        scale=1000, crs=None, aoi_name="agri",
                        bucket=GCS_BUCKET, version=None, nodata=None):
    """
    Export the full covariate stack as a GeoTIFF to Google Cloud Storage.
    GCS is directly accessible via gsutil using the same EE credentials,
    avoiding the Drive API scope restrictions.
    """
    if aoi is None: raise ValueError("aoi must be provided: pass cfg.aoi")
    crs      = crs or EPSG
    gcs_path = f"{aoi_name}/{_file_name('stack', season_year, aoi_name, version)}"

    # Cast all bands to Float32
    stack_img = stack_img.toFloat()

    kwargs = dict(
        image           = stack_img,
        description     = _file_name("stack", season_year, aoi_name, version),
        bucket          = bucket,
        fileNamePrefix  = gcs_path,
        region          = aoi,
        scale           = scale,
        crs             = crs,
        maxPixels       = EXPORT["max_pixels"],
        fileFormat      = EXPORT["file_format"],
    )
    if nodata is not None:
        kwargs["formatOptions"] = {"noData": float(nodata)}
    task = ee.batch.Export.image.toCloudStorage(**kwargs)

    task.start()
    print(f"[export] GCS task submitted   : {task.id}  →  gs://{bucket}/{gcs_path}.tif")
    return task


def export_stack_to_asset(stack_img, season_year, aoi=None,
                          scale=1000, crs=None, aoi_name="agri", version=None):
    """
    Export the full covariate stack as a GEE Image Asset.
    Deletes any existing asset at the target path before exporting,
    so re-runs on the same AOI/season never fail with 'cannot overwrite'.
    """
    if aoi is None: raise ValueError("aoi must be provided: pass cfg.aoi")
    crs          = crs or EPSG
    asset_folder = EXPORT["asset_folder"].format(
        gee_project="enfield-eos", aoi_name=aoi_name
    )
    asset_id = f"{asset_folder}/{_asset_name('stack', season_year, aoi_name, version)}"

    # Create parent asset folder if it doesn't exist
    try:
        ee.data.createAsset({"type": "Folder"}, asset_folder)
        print(f"[export] Created asset folder : {asset_folder}")
    except Exception:
        pass   # folder already exists

    # Delete existing asset at target path to allow overwrite
    try:
        ee.data.deleteAsset(asset_id)
        print(f"[export] Deleted existing asset: {asset_id}")
    except Exception:
        pass   # asset doesn't exist yet: fine: continue

    # Cast all bands to Float32
    stack_img = stack_img.toFloat()

    task = ee.batch.Export.image.toAsset(
        image=stack_img,
        description=_asset_name("stack", season_year, aoi_name, version),
        assetId=asset_id,
        region=aoi,
        scale=scale,
        crs=crs,
        maxPixels=EXPORT["max_pixels"],
        pyramidingPolicy={".default": "mean"},
    )

    task.start()
    print(f"[export] Asset task submitted  : {task.id}  →  {asset_id}")
    return task


# ---------------------------------------------------------------------------
# CSV parcel export
# ---------------------------------------------------------------------------

def export_parcels_to_drive(parcel_fc, season_year):
    """
    Export LPIS parcel-sampled covariate table as CSV to Google Drive.

    Parameters
    ----------
    parcel_fc : ee.FeatureCollection
        Output of stack.sample_at_parcels().
    season_year : int
        Growing season year (used in file naming).

    Returns
    -------
    ee.batch.Task
        Submitted GEE export task.
    """
    task = ee.batch.Export.table.toDrive(
        collection=parcel_fc,
        description=_file_name("parcels", season_year),
        folder=EXPORT["drive_folder"],
        fileNamePrefix=_file_name("parcels", season_year),
        fileFormat="CSV",
    )

    task.start()
    print(f"[export] Parcel CSV submitted  : {task.id}  ({season_year})")
    return task


# ---------------------------------------------------------------------------
# Task monitoring
# ---------------------------------------------------------------------------

def monitor_tasks(tasks, poll_interval=30):
    """
    Block and poll GEE task status until all tasks complete or fail.

    Parameters
    ----------
    tasks : list of ee.batch.Task
        Tasks returned by export functions.
    poll_interval : int
        Seconds between status polls. Default 30.
    """
    pending = {t.id: t for t in tasks}
    failed = []
    print(f"\n[monitor] Watching {len(pending)} task(s)...")

    while pending:
        time.sleep(poll_interval)
        completed = []

        for task_id, task in pending.items():
            status = task.status()
            state  = status["state"]

            if state == "COMPLETED":
                print(f"[monitor] COMPLETED : {task_id}")
                completed.append(task_id)
            elif state == "FAILED":
                print(f"[monitor] FAILED    : {task_id}")
                print(f"          Error     : {status.get('error_message', 'unknown')}")
                completed.append(task_id)
                failed.append(task_id)
            else:
                print(f"[monitor] {state:12s}: {task_id}")

        for task_id in completed:
            del pending[task_id]

    print("[monitor] All tasks resolved.")
    return failed


def check_task_status(tasks):
    """
    Print current status of all tasks without blocking.

    Parameters
    ----------
    tasks : list of ee.batch.Task
    """
    for task in tasks:
        status = task.status()
        print(f"  {status['state']:12s} : {task.id}  ({status.get('description','')})")


# ---------------------------------------------------------------------------
# Full season export orchestrator
# ---------------------------------------------------------------------------

def export_season(
    stack_img,
    parcel_fc,
    season_year,
    aoi=None,
    drive_folder=None,
    aoi_name="agri",
    scale=1000,
    crs=None,
    export_asset=True,
    export_drive=True,
    export_csv=True,
    version=None,
    nodata=None,
):
    """
    Submit all export tasks for one growing season.

    Parameters
    ----------
    stack_img : ee.Image
        Output of stack.build_full_stack().
    parcel_fc : ee.FeatureCollection
        Output of stack.sample_at_parcels(). Pass None to skip CSV export.
    season_year : int
        Target growing season year.
    aoi : ee.Geometry, optional
        Export region. Defaults to config.AOI.
    export_asset : bool
        Export stack as GEE asset. Default True.
    export_drive : bool
        Export stack as GeoTIFF to GCS. Default True.
    export_csv : bool
        Export parcel CSV to Drive. Default True.

    Returns
    -------
    list of ee.batch.Task
        All submitted tasks.
    """
    tasks = []

    if export_asset:
        tasks.append(export_stack_to_asset(
            stack_img, season_year, aoi,
            scale=scale, crs=crs, aoi_name=aoi_name, version=version,
        ))

    if export_drive:
        tasks.append(export_stack_to_gcs(
            stack_img, season_year, aoi,
            scale=scale, crs=crs, aoi_name=aoi_name,
            version=version, nodata=nodata,
        ))

    if export_csv and parcel_fc is not None:
        tasks.append(export_parcels_to_drive(parcel_fc, season_year))

    print(f"\n[export] {len(tasks)} task(s) submitted for season {season_year}.")
    return tasks


def export_all_seasons(
    stack_fn,
    parcel_fn=None,
    aoi=None,
    **export_kwargs,
):
    """
    Submit export tasks for all seasons defined in config.SEASONS.

    Parameters
    ----------
    stack_fn : callable
        Function that accepts season_year and returns an ee.Image stack.
        Typically a lambda wrapping stack.build_full_stack().
    parcel_fn : callable, optional
        Function that accepts (stack_img, season_year) and returns
        an ee.FeatureCollection. Typically stack.sample_at_parcels().
    aoi : ee.Geometry, optional
        Export region. Defaults to config.AOI.
    **export_kwargs
        Passed through to export_season().

    Returns
    -------
    dict
        {season_year: [tasks]} for all seasons.
    """
    all_tasks = {}

    for season_year in SEASONS:
        print(f"\n[export] Preparing season {season_year}...")
        stack_img = stack_fn(season_year)
        parcel_fc = parcel_fn(stack_img, season_year) if parcel_fn else None
        tasks     = export_season(stack_img, parcel_fc, season_year,
                                  aoi=aoi, **export_kwargs)
        all_tasks[season_year] = tasks

    return all_tasks


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ee.Initialize(project="enfield-eos")

    from ingest.sentinel2 import build_s2_collection
    from ingest.sentinel1 import build_s1_collection
    from ingest.rainfall  import build_rainfall_collection
    from ingest.soil      import build_soil_stack
    from harmonics        import fit_harmonics
    from stack            import build_full_stack, sample_at_parcels

    print("Building pipeline inputs...")
    s2       = build_s2_collection()
    s1       = build_s1_collection()
    rainfall = build_rainfall_collection()
    soil     = build_soil_stack()

    merged = s2.select(["NDVI","EVI","NDWI","LSWI"]).merge(
             s1.select(["VV","VH","VV_VH_ratio"]))
    coef   = fit_harmonics(merged)

    print("Building stack for 2021...")
    stack = build_full_stack(s2, s1, rainfall, coef, soil, season_year=2021)

    # Submit export tasks (asset + drive raster; skip CSV if no LPIS available)
    tasks = export_season(
        stack_img=stack,
        parcel_fc=None,
        season_year=2021,
        export_asset=True,
        export_drive=True,
        export_csv=False,
    )

    print("\nTask status after submission:")
    check_task_status(tasks)
