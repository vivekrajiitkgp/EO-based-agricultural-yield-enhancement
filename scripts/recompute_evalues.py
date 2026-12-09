"""
recompute_evalues.py
--------------------
Recompute the E-value column from an EXISTING run, without refitting
anything, on the standardised contrast:

    d = |ATE| * SD(T) / SD(Y),  RR = exp(0.91 d),  E = RR + sqrt(RR (RR - 1))

SD(T) and SD(Y) are taken from the same DML input CSV, loaded through the
same `load_parcel_data` call used by run_dml.py, so they are computed on
exactly the rows the estimator saw.

Usage:
    python scripts/recompute_evalues.py \
        --input   dml_inputs/paphos_100m_all_seasons.csv \
        --ate     dml_outputs_paphos_100m/ate_results.csv \
        --output  dml_outputs_paphos_100m/refutation_evalues_std.csv
"""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dml.data_legacy import load_parcel_data   # noqa: E402
from dml.refutation_legacy import evalue_sensitivity  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="DML input CSV used for the run")
    ap.add_argument("--ate", required=True, help="ate_results.csv of that run")
    ap.add_argument("--output", required=True, help="CSV to write")
    ap.add_argument("--season", type=int, default=None,
                    help="same --season as the original run, if any")
    a = ap.parse_args()

    data = load_parcel_data(a.input, season_year=a.season, verbose=False)
    ate = pd.read_csv(a.ate)
    missing = {"treatment", "outcome", "ATE", "CI_low", "CI_high"} - set(ate.columns)
    if missing:
        sys.exit(f"ate table lacks columns: {sorted(missing)}")

    ev = evalue_sensitivity(SimpleNamespace(ate_table=ate), data, verbose=True)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    ev.to_csv(a.output, index=False)
    print(f"\nWritten: {a.output}  ({len(ev)} rows, n={len(data.Y):,} cells)")


if __name__ == "__main__":
    main()
