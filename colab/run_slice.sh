#!/usr/bin/env bash
# Next to the learned job on the same machine: setup of the final package in its own folder, then the threshold slice.
set -uo pipefail
cd "$(dirname "$0")/.."; export PYTHONPATH=$PWD/scripts OMP_NUM_THREADS=3; mkdir -p results/logs out data/coco; say() { echo "$(date +%T) [slice] $*"; }
say setup; SETUP_ONLY=1 bash colab/run_retell_s4.sh > results/logs/setup.log 2>&1 || { say FAILED setup; tail -n 20 results/logs/setup.log; exit 1; }
[[ -d data/coco/val2014 ]] || cp -rl /content/job/data/coco/val2014 data/coco/
python explore/combined/threshold_write.py write > results/logs/slice.log 2>&1 || { say FAILED; tail -n 20 results/logs/slice.log; exit 1; }
tar -czf /content/job/out/slice.part explore/combined/out/slice_fit.json explore/combined/out/slice_dev.json && mv /content/job/out/slice.part /content/job/out/slice.tgz; say DONE
