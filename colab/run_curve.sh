#!/usr/bin/env bash
# What makes Check work (explore/learned/eye_curve.py), in /content/job.
set -uo pipefail
cd "$(dirname "$0")/.."; export PYTHONPATH=$PWD/scripts OMP_NUM_THREADS=2; say() { echo "$(date +%T) [curve] $*"; }; X=explore/learned/eye_curve.py; D=data/cache/learned/curve
python $X zero owl > results/logs/curve_zero.log 2>&1 && say "zero and owl done" || { say "FAILED zero"; tail -n 10 results/logs/curve_zero.log; }
python $X train 1000 4000 16000 > results/logs/curve_train.log 2>&1 && say "training done" || { say "FAILED train"; tail -n 10 results/logs/curve_train.log; }
tar -czf out/curve.part $D/*.npz results/logs/curve_*.log && mv out/curve.part out/curve.tgz; say DONE
