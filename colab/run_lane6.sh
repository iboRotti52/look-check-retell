#!/usr/bin/env bash
# Direction Z on cocofit only (explore/zoom/PLAN.md); dev stays closed for the combined system. After the second look.
set -uo pipefail
cd "$(dirname "$0")/.."; say() { echo "$(date +%T) [lane6] $*"; }
until grep -qE "LANE5 DONE|second look FAILED" /content/all.log && grep -q "LANE2 DONE" /content/all.log; do sleep 5; done
say "zoom start"
if FIT_ONLY=1 bash explore/zoom/run_zoom_t4.sh > results/logs/lane6_zoom.log 2>&1; then cp zoom_out.tgz out/zoom.part; mv out/zoom.part out/zoom.tgz; say "zoom done"
else say "zoom FAILED"; tail -n 15 results/logs/lane6_zoom.log; tar -czf out/fail_zoom.tgz results/logs/lane6_zoom.log results/logs/zoom_*.log; fi
say LANE6 DONE
