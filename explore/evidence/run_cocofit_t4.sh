#!/usr/bin/env bash
# Rota 2 on one T4: BLIP/OWLv2 features, records, signals, samples and the VQA witness for the cocofit images, shard by shard.
# Every finished shard is usable, so it can be stopped after two (SHARDS="0 1"). Finished parts are skipped on a re-run.
# Run in the directory of colab/run_coco.sh, after explore/evidence/cocofit_split.patch is applied there.
set -euo pipefail
cd "$(dirname "$0")/../.."; mkdir -p results/logs; P=data/cache/pipeline; T0=$SECONDS
say() { echo "$(date +%T) +$(( (SECONDS - T0) / 60 )) min  $*"; }
python -c 'from lcr import coco; coco.SHARDS["fit"]' || { echo "apply explore/evidence/cocofit_split.patch first" >&2; exit 1; }
done_ids() { python -c 'import json,sys; sys.exit(len(json.load(open(sys.argv[1]))) != 1000)' "$1" 2>/dev/null; }
for k in ${SHARDS:-0 1 2}; do
  s=A_cocofit${k}_lcr4
  say "shard $k: features, records, signals"; SPLIT=fit PREP_ONLY=1 SHARDS=$k NAMES="" bash colab/run_coco.sh
  say "shard $k: samples"; done_ids "$P/${s}_cons.json" || python scripts/32_check_consistency.py --stem "$s" > "results/logs/cons_cocofit$k.log" 2>&1
  say "shard $k: VQA witness"; [[ -s $P/${s}_vqaword.json ]] || python explore/evidence/t4_vqa_witness.py --stem "$s" > "results/logs/vqa_cocofit$k.log" 2>&1
  done_ids "$P/${s}_cons.json" || { echo "samples for shard $k are incomplete" >&2; exit 1; }
  tar -czf cocofit_out.tgz $P/A_cocofit[0-2]_lcr4*.json results/logs/*cocofit*.log
  say "shard $k DONE"
done
