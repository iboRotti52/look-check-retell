#!/usr/bin/env bash
# Dress rehearsal of the final run on a fresh machine, on COCO dev (already read): same setup, same stages, no test data.
#   bash colab/run_rehearsal.sh prep      # setup + features, records, signals of cocodev; needs nothing but the package
# The remaining stages run through colab/run_final2.sh itself.
set -euo pipefail
cd "$(dirname "$0")/.."; mkdir -p results/logs out; say() { echo "$(date +%T) [rehearsal] $*"; }
trap 'say FAILED; tail -n 25 results/logs/rehearsal_*.log; tar -czf out/fail_rehearsal.tgz results/logs' ERR
say setup; SETUP_ONLY=1 bash colab/run_retell_s4.sh > results/logs/rehearsal_setup.log 2>&1
say prep; SPLIT=dev PREP_ONLY=1 JOBS=1 NAMES="" bash colab/run_coco.sh > results/logs/rehearsal_prep.log 2>&1
say PREP DONE
