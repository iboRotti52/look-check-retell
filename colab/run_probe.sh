#!/usr/bin/env bash
# Cheap test of the supervised region eye in /content/wide/job (data linked from /content/job): 4,000 images, then our own splits.
cd "$(dirname "$0")/.."; export PYTHONPATH=$PWD/scripts OMP_NUM_THREADS=3; mkdir -p results/logs
{ python explore/learned/region_probe.py extract --part 0 1 --images 4000 && python explore/learned/region_probe.py train && python explore/learned/region_probe.py apply --split cocofit0 cocofit1 cocofit2 cocodev0 cocodev1; } > results/logs/probe.log 2>&1 || { echo FAILED probe; tail -n 12 results/logs/probe.log; exit 1; }
for s in fit dev; do tar -czf /content/job/out/probe_$s.part data/cache/learned/probe_own_coco$s?.npz && mv /content/job/out/probe_$s.part /content/job/out/probe_$s.tgz; done; tar -czf /content/job/out/probe.part data/cache/learned/probe.pt explore/learned/region_probe.json results/logs/probe.log && mv /content/job/out/probe.part /content/job/out/probe.tgz; echo "$(date +%T) [probe] DONE"
