#!/usr/bin/env bash
# The third eye (explore/learned/thingeye.py), in /content/job: training, its own report, then the splits that were already read. Resumes.
set -uo pipefail
cd "$(dirname "$0")/.."; export PYTHONPATH=$PWD/scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2; say() { echo "$(date +%T) [things] $*"; }; D=data/cache/learned/thing; X=explore/learned/thingeye.py
fail() { say "FAILED $1"; tail -n 14 results/logs/things_$1.log; exit 1; }
say train; python $X train "$@" > results/logs/things_train.log 2>&1 || fail train
say apply; python $X apply --split cocofit0 cocofit1 cocofit2 cocodev0 cocodev1 > results/logs/things_apply.log 2>&1 || fail apply
python $X report > results/logs/things_report.log 2>&1 || say "FAILED report"; tail -n 1 results/logs/things_report.log | cut -c1-300
tar -czf out/things.part $D/{tagger.pt,names.json,tagger_report.json,report.json,tag_coco*.npz} results/logs/things_*.log && mv out/things.part out/things.tgz; say DONE
