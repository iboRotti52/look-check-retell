#!/usr/bin/env bash
# The second eye with rival verbs (explore/roots/eylem_sayi/rivaleye.py), in /content/job: training, then the splits that were already read. Resumes.
set -uo pipefail
cd "$(dirname "$0")/.."; export PYTHONPATH=$PWD/scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2; say() { echo "$(date +%T) [words] $*"; }; D=data/cache/learned/rival; X=explore/roots/eylem_sayi/rivaleye.py
fail() { say "FAILED $1"; tail -n 14 results/logs/words_$1.log; exit 1; }
say train; python $X train "$@" > results/logs/words_train.log 2>&1 || fail train
grep held-out results/logs/words_train.log; say apply; python $X apply --split cocofit0 cocofit1 cocofit2 cocodev0 cocodev1 > results/logs/words_apply.log 2>&1 || fail apply
tar -czf out/words.part $D/{tagger.pt,names.json,tagger_report.json,tag_coco*.npz} results/logs/words_*.log && mv out/words.part out/words.tgz; say DONE
