#!/usr/bin/env bash
# All candidate Retell systems on the human-labelled COCO development split (docs/RETELL_S4_PROTOKOL.md, "LCR-S").
# Waits for SPLIT=dev PREP_ONLY=1 colab/run_coco.sh (log given as $1), then runs in the same directory.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -n ${1:-} ]]; then until grep -q "PREP DONE" "$1"; do grep -q "FAILED" "$1" && { echo "preparation failed"; exit 1; }; sleep 10; done; fi
say() { echo "$(date +%T) $*"; }
say samples; printf '%s\n' cocodev0 cocodev1 | xargs -P "${JOBS:-1}" -I{} sh -c 'python scripts/32_check_consistency.py --stem A_{}_lcr4 > results/logs/cons_{}.log 2>&1'
[[ -s data/cache/pipeline/retell_eval_B_cal_S-share@rand.json ]] || { say "LCR-S on B_cal"; python scripts/57_subtract.py run --split B_cal --show > results/logs/subtract_B_cal.log 2>&1; }
for s in cocodev0 cocodev1; do [[ -s data/cache/pipeline/coco_eval_${s}_S-share@rand.json ]] && continue
  say "LCR-S on $s"; python scripts/57_subtract.py run --split $s > results/logs/subtract_$s.log 2>&1; done
for n in ${NAMES:-b0plus_s4c_lcr4 ours_s4c_lcr4}; do until [[ -s results/retell_$n.json ]]; do [[ -e out/fail_retell.tgz ]] && exit 1; sleep 10; done; done   # training lane
say "other systems and score"; SPLIT=dev JOBS=${JOBS:-1} NAMES="${NAMES:-b0plus_s4c_lcr4 ours_s4c_lcr4}" bash colab/run_coco.sh
tar -czf dev_compare_out.tgz results/coco_chair_dev_*.json results/logs data/cache/pipeline/coco_eval_cocodev*.json \
    data/cache/pipeline/A_cocodev*.json data/cache/pipeline/retell_eval_B_cal_S-*.json
say "DEV COMPARE DONE"
