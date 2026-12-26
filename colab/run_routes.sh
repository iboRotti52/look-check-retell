#!/usr/bin/env bash
# Routes 2 and 3 (explore/ROTALAR.md) after the development comparison. Run in /content; job directory /content/coco.
set -euo pipefail
cd /content
until grep -q "DEV COMPARE DONE" dev.log; do sleep 20; done
tar xzf fit_job.tgz -C coco --exclude='data/*'; tar xzf fit_job.tgz -C job data/coco
echo "$(date +%T) route 2: cocofit"; (cd coco && bash explore/evidence/run_cocofit_t4.sh)
tar xzf look_code.tgz -C coco
echo "$(date +%T) route 3: look"; (cd coco && bash explore/decoding/run_look_t4.sh)
echo "$(date +%T) ROUTES DONE"
