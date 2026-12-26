#!/usr/bin/env bash
# The deciding experiment (docs/RETELL_S4_PROTOKOL.md, "İkinci bakış"), as soon as the cocofit records exist. Replaces the blanking test.
set -uo pipefail
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "$(date +%T) [lane5] $*"; }
until [[ -s out/cocofit.tgz ]]; do sleep 3; done
sleep 5; pkill -f run_look_t4.sh; pkill -f explore/decoding/look; H=explore/second_look; F="A_cocofit0_lcr4 A_cocofit1_lcr4 A_cocofit2_lcr4"
say "second look start"
{ python $H/second_look.py extract --stems $F && python $H/second_look.py extract --large --stems $F && python $H/analyse.py; } > results/logs/lane5.log 2>&1 \
  || { say "second look FAILED"; tail -n 15 results/logs/lane5.log; tar -czf out/fail_second.tgz results/logs/lane5.log; exit 1; }
tar -czf out/second.part $H/report.json results/logs/lane5.log data/cache/pipeline/A_cocofit?_lcr4_{second,large}.npz; mv out/second.part out/second.tgz
say LANE5 DONE
