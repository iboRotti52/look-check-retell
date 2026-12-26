#!/usr/bin/env bash
# CEM+ (docs/RETELL_S4_PROTOKOL.md): one training run, its intervention test, then the same executor role as CEM on cocofit.
set -uo pipefail
cd "$(dirname "$0")/.."; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; say() { echo "$(date +%T) [lane8] $*"; }
C=data/cache/ckpt/retell_ours_cemplus_lcr4_A; say "cemplus start"
[[ -s $C.json ]] || python scripts/06_train_retell.py --mode ours --attn lcr --no-epoch-eval --tag cemplus --cem 0.5 --cem-target 1.0 > results/logs/lane8_train.log 2>&1 || { say "cemplus FAILED"; tail -n 12 results/logs/lane8_train.log; tar -czf out/fail_cemplus.tgz results/logs/lane8_train.log; exit 1; }
tar -czf out/ckpt_cemplus.part $C.pt $C.json results/retell_ours_cemplus_lcr4.json results/logs/lane8_train.log data/cache/pipeline/retell_ours_cemplus_lcr4*_outputs.json && mv out/ckpt_cemplus.part out/ckpt_cemplus.tgz
say "cemplus trained"
python scripts/53_retell_eval.py trained --split B_cal --name ours_cemplus_lcr4 > results/logs/lane8_int.log 2>&1 && tar -czf out/interventions_cemplus.tgz data/cache/pipeline/retell_eval_B_cal_ours_cemplus_lcr4*.json || say "interventions FAILED"
until [[ -s out/cocofit.tgz ]]; do sleep 5; done
until grep -qE "\[lane7\] (LANE7 DONE|cem executor)" /content/all.log; do sleep 5; done
python explore/cem/per_claim.py --name ours_cemplus_lcr4 --split cocofit0 cocofit1 cocofit2 > results/logs/lane8_exec.log 2>&1 && tar -czf out/cemplus_exec.tgz explore/cem/out/ours_cemplus_* && say "cemplus executor done" || { say "cemplus executor FAILED"; tail -n 12 results/logs/lane8_exec.log; }
say LANE8 DONE
