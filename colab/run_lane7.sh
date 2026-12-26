#!/usr/bin/env bash
# The CEM pathway as an executor on cocofit, and its intervention captions on B_cal (docs/RETELL_S4_PROTOKOL.md). After direction Z.
set -uo pipefail
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; say() { echo "$(date +%T) [lane7] $*"; }
say "interventions cem start"
python scripts/53_retell_eval.py trained --split B_cal --name ours_cem_lcr4 > results/logs/lane7_int.log 2>&1 && python scripts/60_interventions.py ours_s4c_lcr4 ours_cem_lcr4 > results/logs/lane7_int60.log 2>&1 \
  && tar -czf out/interventions_cem.tgz results/retell_interventions_B_cal.json results/logs/lane7_int60.log data/cache/pipeline/retell_eval_B_cal_ours_cem_lcr4*.json || { say "interventions FAILED"; tail -n 8 results/logs/lane7_int*.log; }
until [[ -s out/cocofit.tgz ]] && grep -qE "LANE5 DONE|second look FAILED" /content/all.log; do sleep 5; done
say "cem executor start"
python explore/cem/per_claim.py --split cocofit0 cocofit1 cocofit2 > results/logs/lane7_exec.log 2>&1 && tar -czf out/cem_exec.tgz explore/cem/out && say "cem executor done" || { say "cem executor FAILED"; tail -n 12 results/logs/lane7_exec.log; }
say LANE7 DONE
