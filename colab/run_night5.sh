#!/usr/bin/env bash
# When the development run of the word-by-word chain is through: the same frozen chain on the test pictures, then the paused test of version two.
set -uo pipefail
D=/content/dev/job/out; say() { echo "$(date +%T) [night] $*"; }
say "waiting for the development run"; until [[ -s $D/v3_chain.tgz ]]; do [[ -s $D/v3_failed.tgz ]] && { say "FAILED word by word on development pictures"; break; }; sleep 20; done; sleep 20
cd /content/job; if [[ -s $D/v3_chain.tgz ]]; then tar xzf /content/v3test.tgz -C /content 2>/dev/null; bash colab/run_v3_test.sh || say "FAILED word by word on the test"; fi
bash colab/run_v2_test.sh || say "FAILED version two on the test"; say "NIGHT DONE"
