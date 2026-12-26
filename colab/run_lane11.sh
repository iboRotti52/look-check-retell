#!/usr/bin/env bash
# The full combination on cocofit (docs/RETELL_S4_PROTOKOL.md, "Tam birleşim").
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; say() { echo "$(date +%T) [lane11] $*"; }
say "zoomed start"; python explore/combined/zoomed.py --split cocofit0 --limit 4 > results/logs/lane11.log 2>&1 && rm explore/combined/out/zoomed_cocofit0.json \
  && python explore/combined/zoomed.py --split cocofit0 cocofit1 cocofit2 >> results/logs/lane11.log 2>&1 && tar -czf out/route3.tgz explore/combined/out && say "zoomed done" || { say "zoomed FAILED"; tail -n 12 results/logs/lane11.log; }
