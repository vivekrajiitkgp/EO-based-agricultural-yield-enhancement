"""
download_exports.py
-------------------
Downloads GEE-exported GeoTIFF stacks from Google Cloud Storage into a
structured local folder hierarchy:

    downloads/
    └── agri_causal_{aoi}/
        └── {resolution}m/
            ├── cyprus_agri_stack_2020_v1.tif
            ├── cyprus_agri_stack_2021_v1.tif
            └── cyprus_agri_stack_2022_v1.tif

Uses gsutil with appropriately configured GCP credentials — no Drive API
scopes required.

GCS bucket: enfield-eos-agri-exports
GCS path:   {aoi_name}/cyprus_agri_stack_{year}_v1.tif

Usage:
    python download_exports.py --aoi paphos --resolution 1000
    python download_exports.py --aoi paphos --resolution 1000 --dry-run
"""

import argparse
import subprocess
import sys
import os
from pathlib import Path

GCS_BUCKET   = os.environ.get("AGRI_GCS_BUCKET", "enfield-eos-agri-exports")
GCS_PROJECT  = "enfield-eos"


def download_exports(aoi, resolution, base_dir="downloads",
                     dry_run=False, verbose=True, key_file=None,
                     bucket=GCS_BUCKET):
    gcs_prefix = f"gs://{bucket}/{aoi}/"
    local_dir  = Path(base_dir) / f"agri_causal_{aoi}" / f"{resolution}m"

    if verbose:
        print(f"\n[download] GCS source   : {gcs_prefix}")
        print(f"[download] Local target : {local_dir}")

    result = subprocess.run(["which", "gsutil"], capture_output=True)
    if result.returncode != 0:
        print("[download] ERROR: gsutil not found. Install gcloud CLI.")
        sys.exit(1)

    # Activate service account for headless cluster auth
    if key_file:
        if verbose:
            print(f"[download] Activating service account from: {key_file}")
        act = subprocess.run(
            ["gcloud", "auth", "activate-service-account",
             f"--key-file={key_file}"],
            capture_output=True, text=True
        )
        if act.returncode != 0:
            print(f"[download] ERROR activating service account: {act.stderr}")
            sys.exit(1)
        subprocess.run(
            ["gcloud", "config", "set", "project", GCS_PROJECT],
            capture_output=True
        )
        if verbose:
            print("[download] Service account activated.")

    list_cmd = ["gsutil", "ls", gcs_prefix]
    result   = subprocess.run(list_cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print(f"[download] ERROR: Could not list GCS path: {gcs_prefix}")
        print(f"  {result.stderr.strip()}")
        sys.exit(1)

    tif_files = [
        f.strip() for f in result.stdout.strip().split("\n")
        if f.strip().endswith(".tif")
    ]

    if not tif_files:
        print(f"[download] No .tif files found at {gcs_prefix}")
        sys.exit(1)

    if verbose:
        print(f"[download] Found {len(tif_files)} .tif file(s):")
        for f in tif_files:
            print(f"    {f}")

    if dry_run:
        print("[download] Dry run — no files downloaded.")
        return local_dir

    local_dir.mkdir(parents=True, exist_ok=True)

    for gcs_path in tif_files:
        filename  = Path(gcs_path).name
        dest_path = local_dir / filename

        if dest_path.exists() and dest_path.stat().st_size > 0:
            if verbose:
                print(f"    {filename}: already exists, skipping.")
            continue

        if verbose:
            print(f"    Downloading {filename}...")

        result = subprocess.run(
            ["gsutil", "-m", "cp", gcs_path, str(dest_path)],
            capture_output=not verbose, text=True
        )
        if result.returncode != 0:
            print(f"[download] ERROR: {result.stderr}")
            sys.exit(1)

    print(f"\n[download] Complete. Files in: {local_dir.resolve()}")
    return local_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download GEE-exported GeoTIFFs from Google Cloud Storage"
    )
    parser.add_argument("--aoi",        "-a", required=True)
    parser.add_argument("--resolution", "-r", type=int, required=True)
    parser.add_argument("--base-dir",   default="downloads")
    parser.add_argument("--bucket",     default=GCS_BUCKET)
    parser.add_argument("--key-file",   default=None,
                        help="Path to GCP service account JSON key file "
                             "for headless cluster auth.")
    parser.add_argument("--dry-run",    action="store_true")
    args = parser.parse_args()

    download_exports(
        aoi        = args.aoi,
        resolution = args.resolution,
        base_dir   = args.base_dir,
        dry_run    = args.dry_run,
        verbose    = True,
        key_file   = args.key_file,
        bucket     = args.bucket,
    )
