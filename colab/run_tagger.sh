#!/usr/bin/env bash
# The seeing Check beside the wide lane, in the same job folder: images and annotations are already there. Resumes.
set -uo pipefail
cd "$(dirname "$0")/.."; export PYTHONPATH=$PWD/scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2; say() { echo "$(date +%T) [tagger] $*"; }
fail() { say "FAILED $1"; tail -n 14 results/logs/tagger_$1.log; exit 1; }
say train; python explore/learned/tagger.py train "$@" > results/logs/tagger_train.log 2>&1 || fail train
grep held-out results/logs/tagger_train.log; say apply; python explore/learned/tagger.py apply --split cocofit0 cocofit1 cocofit2 cocodev0 cocodev1 > results/logs/tagger_apply.log 2>&1 || fail apply
tar -czf out/tagger.part data/cache/learned/{tagger.pt,tag_coco*.npz} explore/learned/tagger_report.json results/logs/tagger_*.log && mv out/tagger.part out/tagger.tgz; say DONE
