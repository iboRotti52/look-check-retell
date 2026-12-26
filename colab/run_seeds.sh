#!/usr/bin/env bash
# Error bars of the label curve (explore/learned/eye_curve.py), in /content/job. Resumes.
set -uo pipefail
cd "$(dirname "$0")/.."; export PYTHONPATH=$PWD/scripts OMP_NUM_THREADS=4; say() { echo "$(date +%T) [seeds] $*"; }; X=explore/learned/eye_curve.py; D=data/cache/learned/curve
python $X train 1000:1 4000:1 16000:1 1000:2 4000:2 16000:2 78783:1 > results/logs/seeds_train.log 2>&1 && say "training done" || { say "FAILED train"; tail -n 10 results/logs/seeds_train.log; }
python $X seeds > results/logs/seeds_system.log 2>&1 && say "systems done" || { say "FAILED system"; tail -n 10 results/logs/seeds_system.log; }
tar -czf out/seeds.part $D/n*s?_*.npz $D/out_n*s? $D/belief.json $D/n78783s1/tagger.pt results/logs/seeds_*.log && mv out/seeds.part out/seeds.tgz; say DONE
