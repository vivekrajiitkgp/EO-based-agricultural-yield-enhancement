#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# run_paphos_robustness.sh: robustness runs of the article, unattended
#
#   1  first look with histogram gradient boosting   (well under an hour)
#   2  article runs with the stacking ensemble       (about 13 hours on the
#      workstation that produced the main results)
#
# No Earth Engine access is needed: the input is the exported table of the
# main runs. Start without a terminal multiplexer:
#   nohup ./run_paphos_robustness.sh > logs/paphos_robustness.log 2>&1 &
#   tail -f logs/paphos_robustness.log
# Finished stages are skipped, so the script can be started again after an
# interruption and continues where it stopped.
# ---------------------------------------------------------------------------
set -uo pipefail
cd "$(dirname "$0")"

IN="${IN:-dml_inputs/paphos_100m_v2_all_seasons.csv}"
OUT="${OUT:-dml_outputs_paphos_100m_v2_robustness}"
REPS="${REPS:-10}"
export AGRI_INNER_THREADS="${AGRI_INNER_THREADS:-4}"
export PYTHONUNBUFFERED=1
# the elastic net repeats a convergence notice for every fit, which fills the log
export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore::UserWarning}"
mkdir -p logs

if [[ ! -f "$IN" ]]; then
    echo "input table not found: $IN (set IN=/path/to/table.csv)"; exit 1
fi

stamp() { date '+%Y-%m-%d %H:%M:%S'; }

echo "[$(stamp)] 1/2 first look (hgb)"
python run_robustness.py --input "$IN" --output-dir "${OUT}_quick" \
    --learner hgb --reps "$REPS" --all-treatments
rc=$?; echo "[$(stamp)] first look finished, exit $rc"

echo "[$(stamp)] 2/2 article runs (stacking4h)"
python run_robustness.py --input "$IN" --output-dir "$OUT" \
    --learner stacking4h --reps "$REPS"
rc=$?; echo "[$(stamp)] article runs finished, exit $rc"
