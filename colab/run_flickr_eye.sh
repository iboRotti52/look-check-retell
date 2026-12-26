#!/usr/bin/env bash
# Check from Flickr8k alone (explore/learned/flickr_eye.py), on a fresh machine: exam_job.tgz + flickr_job.tgz in /content/job.
set -uo pipefail
cd "$(dirname "$0")/.."; export PYTHONPATH=$PWD/scripts OMP_NUM_THREADS=4; mkdir -p results/logs out data/cache/learned/curve; say() { echo "$(date +%T) [flickr] $*"; }; X=explore/learned/flickr_eye.py
say setup; SETUP_ONLY=1 bash colab/run_retell_s4.sh > results/logs/setup.log 2>&1 || { say FAILED setup; tail -n 15 results/logs/setup.log; exit 1; }
tar xzf /content/flickr_job.tgz      # the drafts, after the release files
python -c "
import sys; sys.path[:0]=['explore/combined','.']
import named
from lcr import coco, cache
coco.register(); coco.IMAGES.mkdir(parents=True, exist_ok=True); named.fetch([r['id'] for s in ('cocofit0','cocofit1','cocofit2','cocodev0','cocodev1') for r in cache.load_json(f'data/cache/pipeline/A_{s}_lcr4.json')])" > results/logs/fetch.log 2>&1 || { say FAILED fetch; tail -n 8 results/logs/fetch.log; exit 1; }
for t in train system; do say $t; python $X $t > results/logs/flickr_$t.log 2>&1 || { say "FAILED $t"; tail -n 14 results/logs/flickr_$t.log; exit 1; }; done
D=data/cache/learned/curve; tar -czf out/f.part $D/flickr_*.npz $D/out_flickr $D/belief_flickr.json $D/flickr/tagger.pt results/logs/flickr_*.log && mv out/f.part out/flickr_eye.tgz; say DONE
