#!/usr/bin/env bash
# Yön U (explore/utility/PLAN.md): after cocofit exists and the CEM training has freed its memory.
set -uo pipefail
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "$(date +%T) [lane4] $*"; }
until [[ -s out/cocofit.tgz ]] && grep -q "LANE2 DONE" /content/all.log; do sleep 5; done
say "utility start"
if bash explore/utility/run_utility.sh > results/logs/lane4_utility.log 2>&1; then cp utility_out.tgz out/utility.part; mv out/utility.part out/utility.tgz; say "utility done"
else say "utility FAILED"; tail -n 15 results/logs/lane4_utility.log; tar -czf out/fail_utility.tgz results/logs $(ls utility_out.tgz 2>/dev/null); fi
say LANE4 DONE
