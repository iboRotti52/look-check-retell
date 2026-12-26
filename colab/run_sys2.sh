#!/usr/bin/env bash
# The one exam of the second system on dev, the crashed fitting split, and Look against the detector on words outside COCO. In /content/job. Resumes.
set -uo pipefail
cd "$(dirname "$0")/.."; export PYTHONPATH=$PWD/scripts OMP_NUM_THREADS=2; say() { echo "$(date +%T) [sys2] $*"; }; X=explore/learned; O=explore/combined/out
( python $X/look_words.py write > results/logs/look_words.log 2>&1 && tar -czf out/look.part $O/look_words.json results/logs/look_words.log && mv out/look.part out/look_words.tgz && say "look done: $(tail -n 1 results/logs/look_words.log)" || { say "FAILED look"; tail -n 6 results/logs/look_words.log; } ) &
python $X/eye_system.py --stems cocodev0 cocodev1 cocodev0-git cocodev1-git > results/logs/sys_dev.log 2>&1 || { say "FAILED dev"; tail -n 8 results/logs/sys_dev.log; }
tar -czf out/sysdev.part $O/sys_cocodev?.json $O/sys_cocodev?-git.json results/logs/sys_dev.log && mv out/sysdev.part out/sys_dev.tgz; say "dev done"
python $X/eye_system.py --no-rand --stems cocofit0-n1 cocofit0-n2 cocodev0-n1 cocodev1-n1 cocodev0-n2 cocodev1-n2 > results/logs/sys_noisy.log 2>&1 || { say "FAILED noisy"; tail -n 8 results/logs/sys_noisy.log; }
tar -czf out/sysn.part $O/sys_coco*-n?.json results/logs/sys_noisy.log && mv out/sysn.part out/sys_noisy.tgz; say "noisy done"; wait
