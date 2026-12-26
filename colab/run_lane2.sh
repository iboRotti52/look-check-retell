#!/usr/bin/env bash
# Training lane after the review of 2026-12-23 22:29 (docs/RETELL_S4_PROTOKOL.md): keep LCR-T, its B0+ and one CEM run; no patch
# dropout, no CEM ablations, no learned editor. Checkpoints are archived. Replaces the training lane of colab/run_all.sh.
set -uo pipefail
cd "$(dirname "$0")/.."; mkdir -p out
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
C=data/cache/ckpt
say() { echo "$(date +%T) [lane2] $*"; }
ship() { local t=out/$1.tgz; shift; tar -czf "$t.part" "$@" && mv "$t.part" "$t"; }
run() { local n=$1; shift; say "$n start"; if "$@" > "results/logs/lane2_$n.log" 2>&1; then say "$n done"; else say "$n FAILED"; tail -n 15 "results/logs/lane2_$n.log"; tar -czf "out/fail_$n.tgz" results/logs; return 1; fi; }
until [[ -s $C/retell_ours_s4c_lcr4_A.json ]]; do sleep 3; done       # written last, after the B_cal diagnostic
pkill -f colab/run_retell_s4.sh; pkill -f 'tag s4cd'; pkill -xf 'bash colab/run_all.sh'
say "patch-dropout runs cancelled"
ship ckpt_s4c $C/retell_{b0plus,ours}_s4c_lcr4_A.{pt,json} results/retell_{b0plus,ours}_s4c_lcr4.json results/logs/retell_s4c_*.log data/cache/pipeline/retell_*_s4c_lcr4*_outputs.json
run interventions_T python scripts/53_retell_eval.py trained --split B_cal --name ours_s4c_lcr4
ship interventions_T data/cache/pipeline/retell_eval_B_cal_ours_s4c_lcr4*.json
run cem python scripts/06_train_retell.py --mode ours --attn lcr --no-epoch-eval --tag cem --cem 0.5
[[ -s $C/retell_ours_cem_lcr4_A.pt ]] && ship ckpt_cem $C/retell_ours_cem_lcr4_A.{pt,json} results/retell_ours_cem_lcr4.json results/logs/lane2_cem.log data/cache/pipeline/retell_ours_cem_lcr4*_outputs.json
say LANE2 DONE
