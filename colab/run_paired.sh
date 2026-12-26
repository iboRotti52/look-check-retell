#!/usr/bin/env bash
# Retell on evidence that decides the target, in /content/job (pairs and rt_see.npz exist).
set -uo pipefail
cd "$(dirname "$0")/.."; export PYTHONPATH=$PWD/scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2; say() { echo "$(date +%T) [paired] $*"; }; X=explore/learned/retell_eye.py
fail() { say "FAILED $1"; tail -n 12 results/logs/paired_$1.log; exit 1; }
say train; python $X train --paired --steps 3000 > results/logs/paired_train.log 2>&1 || fail train
grep -E "real|none|turned" results/logs/paired_train.log | cut -c1-220; for s in fit dev; do python $X write --paired --split $s > results/logs/paired_write_$s.log 2>&1 || fail write_$s; done
tar -czf out/paired.part data/cache/ckpt/retell_eye_paired.pt explore/learned/retell_eye_paired_report.json explore/combined/out/retell_eye_paired_{fit,dev}.json results/logs/paired_*.log && mv out/paired.part out/retell_eye_paired.tgz; say DONE
