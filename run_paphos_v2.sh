#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# run_paphos_v2.sh: the four estimation runs of the revised paper, unattended
#
#   A  peak_evi and ndvi_integral   (all rows where both are observed)
#   B  greenup_rate                 (rows where the 15 Feb to 15 Mar base is observed)
#   C  proxy sensitivity for A
#   D  proxy sensitivity for B
#
# greenup_rate needs a clear image between 15 Feb and 15 Mar; in season 2021
# (winter 2021/22) most cells have none, so estimating it jointly with the
# other outcomes would drop about 58% of that season from every pair.
#
# Start without tmux:
#   nohup ./run_paphos_v2.sh > logs/paphos_v2_all.log 2>&1 &
#   tail -f logs/paphos_v2_all.log
# A run whose ate_results.csv (or proxy_sensitivity_wide.csv) exists is
# skipped, so the script can be restarted after an interruption.
# ---------------------------------------------------------------------------
set -uo pipefail

IN="${IN:-dml_inputs/paphos_100m_v2_all_seasons.csv}"
OUT="${OUT:-dml_outputs_paphos_100m_v2}"
REPS="${REPS:-10}"
BLOCK_KM="${BLOCK_KM:-2}"
LEARNER="${LEARNER:-stacking4h}"

export AGRI_INNER_THREADS="${AGRI_INNER_THREADS:-4}"   # 8 workers x 2 learners x 4 threads
export PYTHONUNBUFFERED=1
mkdir -p logs

stamp() { date '+%Y-%m-%d %H:%M:%S'; }

main_run() {   # $1 output dir, rest: outcomes
    local dir="$1"; shift
    if [[ -f "$dir/ate_results.csv" ]]; then
        echo "[$(stamp)] skip $dir (ate_results.csv exists)"; return 0
    fi
    echo "[$(stamp)] start $dir  outcomes: $*"
    python run_dml.py --input "$IN" --output-dir "$dir" --outcomes "$@" \
        --learner "$LEARNER" --reps "$REPS" --block-km "$BLOCK_KM" \
        --scale-m 100 --country cyprus
    echo "[$(stamp)] end $dir  exit $?"
}

sens_run() {   # $1 output dir, rest: outcomes
    local dir="$1"; shift
    if [[ -f "$dir/proxy_sensitivity_wide.csv" ]]; then
        echo "[$(stamp)] skip $dir (proxy_sensitivity_wide.csv exists)"; return 0
    fi
    echo "[$(stamp)] start $dir  outcomes: $*"
    python run_proxy_sensitivity.py --input "$IN" --output-dir "$dir" \
        --outcomes "$@" --block-km "$BLOCK_KM"
    echo "[$(stamp)] end $dir  exit $?"
}

main_run "$OUT"          peak_evi ndvi_integral
main_run "${OUT}_greenup" greenup_rate
sens_run "$OUT/sensitivity"          peak_evi ndvi_integral
sens_run "${OUT}_greenup/sensitivity" greenup_rate

echo "[$(stamp)] all runs finished"
