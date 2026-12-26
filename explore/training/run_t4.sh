#!/usr/bin/env bash
# Route 1 on one T4 (explore/training/PLAN.md), after colab/run_dev_compare.sh in the same directory.
# Smoke -> train -> step-250 check (stops everything) -> COCO dev -> control if time allows -> fluency -> race table.
#   LIMIT_MIN=60    no optional stage starts if it is projected to pass this
set -euo pipefail
cd "$(dirname "$0")/../.."; L=results/logs; mkdir -p "$L" explore/training/out
LIMIT_MIN=${LIMIT_MIN:-60}; T0=$SECONDS; E="python explore/training/train_editor.py"
say() { echo "$(date +%T) +$(( (SECONDS - T0) / 60 )) min  $*"; }
pack() { tar -czf route1_out.tgz explore/training/out/*.json $(ls explore/training/out/*.csv 2>/dev/null) "$L"/route1_*.log \
         $(ls data/cache/pipeline/coco_eval_cocodev[01]_{E,D,N}-*.json 2>/dev/null) || true; }
trap pack EXIT
for f in results/retell_belief.json results/retell_trust.json results/confusion_table.json data/cache/ckpt/decoder_A.pt \
         data/cache/blip/train.f16.npy data/cache/pipeline/A_B_lcr4.json data/coco/karpathy_dev.json data/coco/chair_synonyms.txt \
         data/cache/pipeline/A_cocodev{0,1}_lcr4{,_capsig,_cons}.json data/cache/blip/cocodev{0,1}.f16.npy \
         data/cache/pipeline/coco_eval_cocodev{0,1}_{B0,S-bel}.json; do
  [[ -s $f ]] || { echo "missing $f" >&2; exit 1; }
done
python -m pytest -q -p no:cacheprovider explore/training > "$L/route1_tests.log" 2>&1 || { tail -n 20 "$L/route1_tests.log"; exit 1; }
stage() { local log=$1; shift; "$@" > "$L/route1_$log.log" 2>&1 || { local c=$?; tail -n 15 "$L/route1_$log.log"; return $c; }; }

rm -rf explore/training/out/smoke explore/training/out/editor_*_smoke.*
say smoke; stage smoke_train $E train --tag smoke --steps 20 --heldout 80
stage smoke_run $E run --split cocodev0 --limit 40 --tag smoke
S=$(sed -n 's/^step 20\/20 .* \([0-9.]*\) min$/\1/p' "$L/route1_smoke_train.log" | awk '{print int($1 * 700 / 20 + 1)}')
say "projected training: at most $S min per arm (includes warm-up)"
(( S <= LIMIT_MIN / 2 )) || { say "too slow for the budget; stopping"; exit 4; }

say "train editor"; A0=$SECONDS; stage train $E train --evidence real || { c=$?; say "STOPPED (exit $c; 3 = step-250 check)"; exit $c; }
ARM=$(( (SECONDS - A0) / 60 + 1 )); grep held-out "$L/route1_train.log"
say "COCO dev"; R0=$SECONDS; stage run $E run --split cocodev0 cocodev1; RUN=$(( (SECONDS - R0) / 60 + 1 ))
say fluency; stage fluency python explore/training/fluency.py; tail -n 1 "$L/route1_fluency.log"
say race; stage race python explore/training/race.py; cat "$L/route1_race.log"; pack         # the main answer is safe now
if (( (SECONDS - T0) / 60 + ARM + RUN / 3 + 4 <= LIMIT_MIN )); then
  say "matched control"; stage control $E train --evidence none; stage control_run $E run --evidence none --split cocodev0 cocodev1
  stage fluency python explore/training/fluency.py; stage race python explore/training/race.py; cat "$L/route1_race.log"
else say "control skipped: projected past $LIMIT_MIN min (report it as not run)"; fi
say "ROUTE 1 DONE"
