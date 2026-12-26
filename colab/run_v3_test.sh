#!/usr/bin/env bash
# The word-by-word chain on the test pictures, on the machine where run_exam.sh witness finished. Frozen files only; no score is computed or printed.
set -uo pipefail
cd "$(dirname "$0")/.."; python explore/v3/freeze.py check || exit 1
QUIET=1 ARMS="other photo" NAMES="coco0 coco1 coco2 coco3 coco4 test test-git" bash colab/run_v3.sh || exit 1
mv out/v3_chain.tgz out/v3_test.tgz; echo "$(date +%T) [v3 test] DONE"
