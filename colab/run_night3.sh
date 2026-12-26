#!/usr/bin/env bash
# After the test of version two on the same machine: extra experiments on development pictures only, in /content/dev/job. The frozen systems do not change.
set -uo pipefail
J=/content/job; D=/content/dev/job; say() { echo "$(date +%T) [extra] $*"; }
say "waiting for the test of version two"; until [[ -s $J/out/v2_test.tgz ]]; do [[ -s $J/out/v2_failed.tgz ]] && { say "version two failed, nothing started"; exit 1; }; sleep 20; done
sleep 30; tar xzf /content/v2d.tgz -C /content/dev && cd $D && mkdir -p out output/witness/v2 && cp -n /content/keep/*.json output/witness/v2/
for t in teach both small; do say $t; bash colab/run_v2.sh $t || say "FAILED $t"; done; say "EXTRA DONE"
