#!/usr/bin/env bash
# Retell on reliable evidence, in /content/job after the drafts of train2014: pairs, the eye on their images, training, texts. Resumes by file.
set -uo pipefail
cd "$(dirname "$0")/.."; export PYTHONPATH=$PWD/scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2; N=${1:-5}; say() { echo "$(date +%T) [eye] $*"; }; X=explore/learned/retell_eye.py
fail() { say "FAILED $1"; tail -n 12 results/logs/eye_$1.log; exit 1; }
[[ $(ls data/cache/learned/u_captions_*of16.json | wc -l) -eq 16 ]] || { say "drafts are missing"; exit 1; }
say "pairs, $N at a time"; for k in $(seq 0 $((N - 1))); do python $X pools --part $k $N > results/logs/eye_pool$k.log 2>&1 & done; wait
[[ $(ls data/cache/learned/rt_pool_*of$N.json | wc -l) -eq $N ]] || fail pool0
tail -qn 1 results/logs/eye_pool?.log; say see; python $X see > results/logs/eye_see.log 2>&1 || fail see
say train; python $X train > results/logs/eye_train.log 2>&1 || fail train
grep -E "pairs|real|none|turned" results/logs/eye_train.log | cut -c1-200
tar -czf out/eye.part data/cache/ckpt/retell_eye.pt explore/learned/retell_eye_report.json results/logs/eye_*.log && mv out/eye.part out/retell_eye.tgz
for s in fit dev; do python $X write --split $s > results/logs/eye_write_$s.log 2>&1 || fail write_$s; done
tar -czf out/eye.part explore/combined/out/retell_eye_{fit,dev}.json && mv out/eye.part out/retell_eye_texts.tgz; say DONE
