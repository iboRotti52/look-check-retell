#!/usr/bin/env bash
# In /content/job, where the training features are. Detector only, beside the rehearsal.
cd "$(dirname "$0")/.."; export PYTHONPATH=$PWD/scripts OMP_NUM_THREADS=3
python explore/learned/region_control.py extract > results/logs/region_extract.log 2>&1 && python explore/learned/region_control.py report > results/logs/region_report.log 2>&1 || { echo FAILED region; tail -n 12 results/logs/region_*.log; exit 1; }
tar -czf out/region.part explore/learned/region_control.json results/logs/region_*.log && mv out/region.part out/region.tgz; echo "$(date +%T) [region] DONE"
