#!/usr/bin/env bash
# Yön U in the colab/run_all.sh job directory, after its `dev` and `cocofit` parts (their inputs are listed below). Re-runs skip finished parts.
#   bash explore/utility/run_utility.sh            # fit on cocofit, stop if the plan says so, else one dev run and the scores
#   FIT_ONLY=1 bash explore/utility/run_utility.sh # CPU only, dev is not opened
set -euo pipefail
cd "$(dirname "$0")/../.."; P=data/cache/pipeline; H=explore/utility; mkdir -p results/logs; export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
say() { echo "$(date +%T) $*"; }
need() { for f in "$@"; do [[ -s $f ]] || { echo "missing: $f" >&2; exit 1; }; done; }
inputs() { need "$P/A_$1_lcr4.json" "$P/A_$1_lcr4_capsig.json" "$P/A_$1_lcr4_cons.json" "data/cache/owl/$1.npz"; }
for k in 0 1 2; do inputs cocofit$k; done
need data/cache/owl/class_queries_single.npy data/coco/karpathy_fit.json data/coco/chair_synonyms.txt results/retell_{belief,trust}.json results/lcr_check4_bundle.json
export LCR_DEVICE=cpu
say "class scores, cocofit"; python $H/extract.py A_cocofit{0,1,2}_lcr4
if [[ ! -s $H/utility_model.json ]]; then
  say fit; python $H/fit_utility.py | tee results/logs/utility_fit.log
  python $H/fit_utility.py --instances-only > results/logs/utility_fit_instances.log
fi
pack() { tar -czf utility_out.tgz $H/*.json results/logs/utility_*.log "$@"; }
pack $P/A_cocofit?_lcr4_allscores.npz
if [[ ${FIT_ONLY:-0} == 1 ]]; then say "UTILITY FIT DONE"; exit 0; fi
python -c "import json,sys; sys.exit(not json.load(open('$H/utility_model.json'))['dev_run'])" || { say "no dev run by the stopping rule"; exit 0; }
for k in 0 1; do inputs cocodev$k; need data/cache/blip/cocodev$k.f16.npy $P/coco_eval_cocodev${k}_{B0,S-s4}.json; done; need data/cache/ckpt/decoder_A.pt
say "class scores, dev"; python $H/extract.py A_cocodev{0,1}_lcr4
unset LCR_DEVICE
say "dev run"; python $H/run_utility.py | tee results/logs/utility_dev.log
say score; REF=$(python -c "import json; m=json.load(open('$H/utility_model.json')); print(m['main'])")
python scripts/55_coco_chair.py score --split dev --reference S-s4 "$REF@rand" > results/logs/utility_score.log
python scripts/58_select_retell.py | tee results/logs/utility_select.log
pack $P/A_coco{fit?,dev?}_lcr4_allscores.npz $P/coco_eval_cocodev?_U-*.json results/coco_chair_dev_2000.json results/retell_selection_dev.json
say "UTILITY DONE"
