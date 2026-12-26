#!/usr/bin/env bash
# After the witness step of the test on the same machine: version two (frozen) on the test pictures. Nothing else.
set -uo pipefail
J=/content/job; say() { echo "$(date +%T) [night] $*"; }
say "waiting for the witness step of the test"; until [[ -s $J/out/exam_witness.tgz ]]; do sleep 20; done
sleep 20; tar xzf /content/v2test.tgz -C /content && cd $J && bash colab/run_v2_test.sh || say "FAILED version two on the test"
say "NIGHT DONE"
