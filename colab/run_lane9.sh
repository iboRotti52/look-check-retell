#!/usr/bin/env bash
# More labelled wrong words for the gate: nucleus drafts of the cocofit images (docs/RETELL_S4_PROTOKOL.md, "Güç sorunu").
set -uo pipefail
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; say() { echo "$(date +%T) [lane9] $*"; }; P=data/cache/pipeline; H=explore/second_look
until grep -qE "LANE5 DONE|second look FAILED" /content/all.log; do sleep 5; done
F=(); for k in 0 1 2; do for n in n1 n2; do F+=("A_cocofit${k}-${n}_lcr4"); done; done
say "records start"
{ python scripts/59_breakeven.py records --split cocofit0 cocofit1 cocofit2 \
  && for k in 0 1 2; do for n in n1 n2; do cp $P/A_cocofit${k}_lcr4_cons.json $P/A_cocofit${k}-${n}_lcr4_cons.json; done; done \
  && for s in "${F[@]}"; do [[ -s $P/${s}_vqaword.json ]] || python explore/evidence/t4_vqa_witness.py --stem $s || exit 1; done \
  && python $H/second_look.py extract --stems "${F[@]}" && python $H/second_look.py extract --large --stems "${F[@]}"; } > results/logs/lane9.log 2>&1 \
  || { say "hard drafts FAILED"; tail -n 12 results/logs/lane9.log; tar -czf out/fail_hard.tgz results/logs/lane9.log; exit 1; }
tar -czf out/hard.part results/logs/lane9.log $P/A_cocofit?-n?_lcr4* && mv out/hard.part out/hard.tgz; say LANE9 DONE
