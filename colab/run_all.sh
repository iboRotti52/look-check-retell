#!/usr/bin/env bash
# The whole development queue on one L4 (or T4), in two lanes that share one directory. Started and watched by
# colab/watch.py from a notebook cell. `run_all.sh evaluation` restarts one lane; finished parts are skipped.
# 22 GB hold the training lane and one evaluation process, not two: keep JOBS=1. Every finished part writes an archive to out/, which the cell downloads at once.
set -uo pipefail
cd "$(dirname "$0")/.."; mkdir -p results/logs out
export JOBS=${JOBS:-1} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "$(date +%T) [$1] ${*:2}"; }
ship() { local t=out/$1.tgz; shift; tar -czf "$t.part" "$@" && mv "$t.part" "$t"; }       # appears only when complete
part() { local lane=$1 name=$2; shift 2; say "$lane" "$name start"
  if "$@" > "results/logs/all_$name.log" 2>&1; then say "$lane" "$name done"; else say "$lane" "$name FAILED"; tail -n 15 "results/logs/all_$name.log"; tar -czf "out/fail_$name.tgz" results/logs; return 1; fi; }

if [[ $# == 0 ]]; then
part setup setup env SETUP_ONLY=1 bash colab/run_retell_s4.sh || exit 1
part setup tests python -m pytest -q -p no:cacheprovider tests/test_subtract.py tests/test_guided.py tests/test_cem.py tests/test_trust.py tests/test_coco_chair.py tests/test_unified_lcr.py || true
fi

training() {
  part train retell bash colab/run_retell_s4.sh && ship retell_s4 $(tar tzf retell_s4_out.tgz)
  until [[ -e out/dev_compare.tgz || -e out/fail_dev.tgz || -e out/fail_dev_prep.tgz ]]; do sleep 10; done
  part train editor bash explore/training/run_t4.sh; [[ -s route1_out.tgz ]] && cp route1_out.tgz out/route1.tgz
  part train cem bash colab/run_retell_cem.sh && ship retell_cem $(tar tzf retell_cem_out.tgz)
}
evaluation() {
  part eval dev_prep env SPLIT=dev PREP_ONLY=1 NAMES="" bash colab/run_coco.sh || return 1
  ship dev_records data/cache/pipeline/A_cocodev?_lcr4*.json
  part eval dev bash colab/run_dev_compare.sh || return 1
  cp dev_compare_out.tgz out/dev_compare.part && mv out/dev_compare.part out/dev_compare.tgz
  part eval cocofit bash explore/evidence/run_cocofit_t4.sh && cp cocofit_out.tgz out/cocofit.tgz
  part eval look bash explore/decoding/run_look_t4.sh && cp look_out.tgz out/look.tgz
}
if [[ $# == 0 ]]; then training & evaluation & wait; else "$1"; say "$1" lane finished; exit; fi
tar -czf out/logs.tgz results/logs
say all QUEUE DONE
