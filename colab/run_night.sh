#!/usr/bin/env bash
# After the witness step of the test on the same machine: the captioner that learns from the witness, on development pictures only, in /content/dev/job.
set -uo pipefail
J=/content/job; D=/content/dev/job; say() { echo "$(date +%T) [night] $*"; }
say "waiting for the witness step of the test"; until [[ -s $J/out/exam_witness.tgz ]]; do sleep 20; done
sleep 20; tar xzf /content/v2d.tgz -C /content/dev && cd $D && mkdir -p out output/witness/v2 && cp -n /content/keep/*.json output/witness/v2/; say "captioner training"; bash colab/run_v2.sh teach both; say "NIGHT DONE"
