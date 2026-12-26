#!/usr/bin/env bash
# The new system on the drafts that the gain rule needs, three at a time, then the training of Retell. In /content/job.
cd "$(dirname "$0")/.."; export PYTHONPATH=$PWD/scripts OMP_NUM_THREADS=2; until grep -q "drafts. DONE" /content/all.log; do sleep 4; done; echo "$(date +%T) [extra] start"
one() { python explore/learned/eye_system.py --no-rand --stems "$@" > results/logs/extra_$1.log 2>&1 || { echo "FAILED extra $1"; tail -n 5 results/logs/extra_$1.log; }; }
one cocofit0 cocofit0-n1 cocofit0-n2 & one cocofit1 cocofit1-n1 cocofit1-n2 & one cocofit2 cocofit2-n1 cocofit2-n2 & one cocodev0-n1 cocodev0-n2 cocodev1-n1 cocodev1-n2 & wait
tar -czf out/extra.part explore/combined/out/eye_cocofit*.json explore/combined/out/eye_cocodev*-n?.json && mv out/extra.part out/eye_extra.tgz; echo "$(date +%T) [extra] DONE"; bash colab/run_eye.sh 5
