#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# run_batch.sh: end-to-end, unattended, multi-AOI runner (pipeline v2)
#
# Per AOI:
#   1. run_pipeline.py --spec v2   Earth Engine export (blocks until done)
#   2. download_exports.py         GeoTIFFs from GCS (v2 files of this AOI only)
#   3. prepare_dml_input.py        merged season table
#   4. run_dml.py                  revised estimation and diagnostics
#   5. run_proxy_sensitivity.py    threshold / specification sensitivity
#
# Resumable: a stage whose output exists is skipped. Fault tolerant: a
# failing AOI is logged and the batch continues. Everything is shown live in
# the terminal and copied to logs/ (tee); Python output is unbuffered.
#
# Usage
#   ./run_batch.sh                      # the paper AOI (paphos)
#   ./run_batch.sh paphos larnaca_plains
#   AOI_SET=cyprus ./run_batch.sh       # all Cyprus AOIs
#   AOI_SET=med ./run_batch.sh          # Mediterranean transferability set
#   SKIP_SENS=1 ./run_batch.sh          # without stage 5
# ---------------------------------------------------------------------------

set -uo pipefail

PROJECT="${PROJECT:-enfield-eos}"
KEY_FILE="${KEY_FILE:-./enfield-pipeline-key.json}"   # never commit this file
LEARNER="${LEARNER:-stacking4h}"
REPS="${REPS:-10}"

export AGRI_INNER_THREADS="${AGRI_INNER_THREADS:-8}"   # Rudolf: 8 workers x 8 threads
export PYTHONUNBUFFERED=1
export AGRI_MAX_ROWS="${AGRI_MAX_ROWS:-}"

CY_AOIS=(paphos nicosia_peristerona larnaca_plains limassol_troodos)
CY_COUNTRIES=(cyprus cyprus cyprus cyprus)
CY_RES=(100 100 100 100)
MED_AOIS=(puglia_tavoliere sicily_catania andalusia_seville alentejo_portugal
          thessaly_greece beauce_france kairouan_tunisia konya_turkey)
MED_COUNTRIES=(italy italy spain portugal greece france tunisia turkey)
MED_RES=(100 100 100 100 100 100 250 250)

case "${AOI_SET:-paper}" in
  cyprus) AOIS=("${CY_AOIS[@]}"); COUNTRIES=("${CY_COUNTRIES[@]}"); RESES=("${CY_RES[@]}") ;;
  med)    AOIS=("${MED_AOIS[@]}"); COUNTRIES=("${MED_COUNTRIES[@]}"); RESES=("${MED_RES[@]}") ;;
  all)    AOIS=("${CY_AOIS[@]}" "${MED_AOIS[@]}")
          COUNTRIES=("${CY_COUNTRIES[@]}" "${MED_COUNTRIES[@]}")
          RESES=("${CY_RES[@]}" "${MED_RES[@]}") ;;
  *)      AOIS=(paphos); COUNTRIES=(cyprus); RESES=(100) ;;
esac

if [ "$#" -gt 0 ]; then
  ALL_A=("${CY_AOIS[@]}" "${MED_AOIS[@]}"); ALL_C=("${CY_COUNTRIES[@]}" "${MED_COUNTRIES[@]}")
  ALL_R=("${CY_RES[@]}" "${MED_RES[@]}")
  AOIS=(); COUNTRIES=(); RESES=()
  for want in "$@"; do
    for i in "${!ALL_A[@]}"; do
      if [ "${ALL_A[$i]}" = "$want" ]; then
        AOIS+=("${ALL_A[$i]}"); COUNTRIES+=("${ALL_C[$i]}"); RESES+=("${ALL_R[$i]}")
      fi
    done
  done
fi

mkdir -p logs dml_inputs
BATCH_LOG="logs/batch_v2_$(date +%Y%m%d_%H%M%S).log"
FAILED=(); DONE=()
echo "Batch start $(date)  AOIs: ${AOIS[*]}  learner: $LEARNER  partitions: $REPS" | tee -a "$BATCH_LOG"

for i in "${!AOIS[@]}"; do
  AOI="${AOIS[$i]}"; COUNTRY="${COUNTRIES[$i]}"; RES="${RESES[$i]}"
  DL_DIR="downloads/agri_causal_${AOI}/${RES}m"
  CSV="dml_inputs/${AOI}_${RES}m_v2_all_seasons.csv"
  OUT="dml_outputs_${AOI}_${RES}m_v2"
  LOG="logs/${AOI}_${RES}m_v2_$(date +%Y%m%d_%H%M%S).log"
  echo -e "\n######## $AOI ($COUNTRY, ${RES} m)  $(date +%H:%M:%S)" | tee -a "$BATCH_LOG"
  ok=1

  if ls "$DL_DIR"/*_v2*.tif >/dev/null 2>&1; then
    echo "  [1/5] export   : v2 downloads present, skipping" | tee -a "$BATCH_LOG"
  else
    echo "  [1/5] export   : Earth Engine (v2), waiting for the tasks" | tee -a "$BATCH_LOG"
    python run_pipeline.py --no-prompt --spec v2 --no-asset --aoi "$AOI" \
        --resolution "$RES" --project "$PROJECT" --key-file "$KEY_FILE" \
        2>&1 | tee -a "$LOG" || ok=0
  fi

  if [ "$ok" -eq 1 ] && ! ls "$DL_DIR"/*_v2*.tif >/dev/null 2>&1; then
    echo "  [2/5] download" | tee -a "$BATCH_LOG"
    python download_exports.py --aoi "$AOI" --resolution "$RES" --version 2 \
        --match-aoi --key-file "$KEY_FILE" 2>&1 | tee -a "$LOG" || ok=0
  fi

  if [ "$ok" -eq 1 ] && [ ! -f "$CSV" ]; then
    echo "  [3/5] prepare  : $CSV" | tee -a "$BATCH_LOG"
    python prepare_dml_input.py --input "$DL_DIR" --output "$CSV" --merge --version 2 \
        2>&1 | tee -a "$LOG" || ok=0
  fi

  if [ "$ok" -eq 1 ] && [ ! -f "$OUT/RESULTS.md" ]; then
    echo "  [4/5] estimate : $OUT" | tee -a "$BATCH_LOG"
    python run_dml.py --input "$CSV" --output-dir "$OUT" --learner "$LEARNER" \
        --reps "$REPS" --scale-m "$RES" --country "$COUNTRY" \
        2>&1 | tee -a "$LOG" || ok=0
  fi

  if [ "$ok" -eq 1 ] && [ -z "${SKIP_SENS:-}" ] && [ ! -f "$OUT/sensitivity/proxy_sensitivity_wide.csv" ]; then
    echo "  [5/5] sensitivity" | tee -a "$BATCH_LOG"
    python run_proxy_sensitivity.py --input "$CSV" --output-dir "$OUT/sensitivity" \
        2>&1 | tee -a "$LOG" || ok=0
  fi

  if [ "$ok" -eq 1 ]; then DONE+=("$AOI"); echo "  DONE -> $OUT" | tee -a "$BATCH_LOG"
  else FAILED+=("$AOI"); echo "  FAILED -> see $LOG" | tee -a "$BATCH_LOG"; fi
done

echo -e "\nBatch end $(date)  done: ${DONE[*]:-none}  failed: ${FAILED[*]:-none}" | tee -a "$BATCH_LOG"
[ "${#FAILED[@]}" -eq 0 ] || exit 1
