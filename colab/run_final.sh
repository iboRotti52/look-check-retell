#!/usr/bin/env bash
# The one final evaluation, after results/retell_frozen.json is written (docs/RETELL_S4_PROTOKOL.md). Colab L4, one process.
#   bash colab/run_final.sh validation     # Flickr8k validation, all rows of the report table
#   bash colab/run_final.sh test           # Flickr8k test
#   bash colab/run_final.sh coco           # COCO Karpathy test, 5,000 images
# NAMES="..."  trained pathways to report (checkpoints in data/cache/ckpt). Outputs are never overwritten by scripts 53, 55, 57.
set -euo pipefail
cd "$(dirname "$0")/.."; mkdir -p results/logs out
[[ -s results/retell_frozen.json ]] || { echo "freeze the method first: results/retell_frozen.json" >&2; exit 1; }
P=data/cache/pipeline; NAMES=${NAMES:-b0plus_s4c_lcr4 ours_s4c_lcr4 ours_cem_lcr4}; W=${1:?validation, test or coco}
for n in $NAMES; do [[ -s data/cache/ckpt/retell_${n}_A.pt ]] || { echo "no checkpoint for $n" >&2; exit 1; }; done
say() { echo "$(date +%T) $*"; }
run() { local log=results/logs/final_$1.log; shift; "$@" > "$log" 2>&1 || { tail -n 20 "$log"; exit 1; }; }
flickr() {
  local s=$1
  if [[ $s == test ]]; then
    say features; run ${s}_features python scripts/02_cache_features.py --splits test
  fi
  [[ -s $P/A_${s}_lcr4.json ]] || { say records; run ${s}_records python scripts/53_retell_eval.py records --split "$s"; }
  if [[ $s == test ]]; then
    say signals; run ${s}_signals python scripts/21_caption_signals.py --stems A_test_lcr4
    say samples; run ${s}_samples python scripts/32_check_consistency.py --stem A_test_lcr4
  fi
  say LCR-S;   run ${s}_subtract python scripts/57_subtract.py run --split "$s" --show
  say guided;  run ${s}_guided python scripts/53_retell_eval.py guided --split "$s"
  say control; run ${s}_control python scripts/53_retell_eval.py control --split "$s"
  for n in $NAMES; do say "$n"; run ${s}_$n python scripts/53_retell_eval.py trained --split "$s" --name "$n"; done
  for r in B0 LCR-R ${NAMES%% *}; do run ${s}_score_$r python scripts/53_retell_eval.py score --split "$s" --reference "$r"; done
  tar -czf out/final_$s.part results/retell_eval_${s}_*.json results/logs/final_${s}_*.log $P/retell_eval_${s}_*.json $P/A_${s}_lcr4*.json
}
case $W in
  validation|test) flickr "$W" ;;
  coco)
    SPLIT=test PREP_ONLY=1 JOBS=1 NAMES="" bash colab/run_coco.sh
    for k in 0 1 2 3 4; do say "samples $k"; run coco_samples$k python scripts/32_check_consistency.py --stem A_coco${k}_lcr4; done
    say LCR-S; run coco_subtract python scripts/57_subtract.py run --split coco0 coco1 coco2 coco3 coco4
    SPLIT=test JOBS=1 NAMES="$NAMES" bash colab/run_coco.sh
    cp coco_test_out.tgz out/final_coco.part ;;
  *) echo "unknown split $W" >&2; exit 1 ;;
esac
mv out/final_$W.part out/final_$W.tgz; say "FINAL $W DONE"
