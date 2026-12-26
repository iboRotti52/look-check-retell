#!/usr/bin/env bash
# Break-even experiment (docs/RETELL_S4_PROTOKOL.md), after the training lane has freed its GPU memory.
set -uo pipefail
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "$(date +%T) [lane3] $*"; }
until grep -q "LANE2 DONE" /content/all.log; do sleep 5; done
for s in records run score; do say "breakeven $s start"
  python scripts/59_breakeven.py $s > results/logs/breakeven_$s.log 2>&1 || { say "breakeven $s FAILED"; tail -n 15 results/logs/breakeven_$s.log; tar -czf out/fail_breakeven.tgz results/logs/breakeven_*.log; exit 1; }
done
tar -czf out/breakeven.part results/breakeven_dev.json results/logs/breakeven_*.log data/cache/pipeline/breakeven_*.json data/cache/pipeline/A_cocodev?-n?_lcr4*.json
mv out/breakeven.part out/breakeven.tgz; say LANE3 DONE
