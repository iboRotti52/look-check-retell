#!/usr/bin/env bash
# All rows of the system with Look first (protocol, "Karar: Look önce"), on data that was already read. In /content/job.
set -uo pipefail
cd "$(dirname "$0")/.."; export PYTHONPATH=$PWD/scripts OMP_NUM_THREADS=2; O=explore/combined/out; mkdir -p $O/onepool; mv $O/sys_coco*.json $O/onepool/ 2>/dev/null
one() { python explore/learned/eye_system.py "${@:2}" > results/logs/sys3_$1.log 2>&1 || { echo "[sys3] FAILED $1"; tail -n 8 results/logs/sys3_$1.log; }; }
one beam --stems cocofit0 cocofit1 cocofit2 cocodev0 cocodev1 cocodev0-git cocodev1-git & one noisy --no-rand --stems cocofit0-n1 cocofit0-n2 cocodev0-n1 cocodev1-n1 & one noisy2 --no-rand --stems cocodev0-n2 cocodev1-n2 & wait
tar -czf out/sys3.part $O/sys_coco*.json results/logs/sys3_*.log && mv out/sys3.part out/sys3.tgz; echo "$(date +%T) [sys3] DONE"
