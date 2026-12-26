#!/usr/bin/env bash
# The system on captioners it never met: drafts, repairs. In /content/job with the eye's scores of cocodev.
set -uo pipefail
cd "$(dirname "$0")/.."; export PYTHONPATH=$PWD/scripts OMP_NUM_THREADS=2; mkdir -p results/logs out; say() { echo "$(date +%T) [newcap] $*"; }
for m in vitgpt2 blipl blip2; do say $m; python explore/external/newcap.py write $m > results/logs/newcap_$m.log 2>&1 && python explore/learned/eye_system.py --no-rand --stems cocodev0-$m cocodev1-$m >> results/logs/newcap_$m.log 2>&1 || { say FAILED $m; tail -n 12 results/logs/newcap_$m.log; }; done
tar -czf out/newcap.part $(ls data/cache/pipeline/A_cocodev?-{vitgpt2,blipl,blip2}_lcr4.json explore/combined/out/eye_cocodev?-{vitgpt2,blipl,blip2}.json) results/logs/newcap_*.log && mv out/newcap.part out/newcap.tgz; say DONE
