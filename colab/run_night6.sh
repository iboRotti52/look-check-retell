#!/usr/bin/env bash
# Development run of the word-by-word chain (already going) -> its test -> objects only: development, test -> the paused test of version two.
set -uo pipefail
D=/content/dev/job; J=/content/job; say() { echo "$(date +%T) [night] $*"; }
say "waiting for the development run"; until [[ -s $D/out/v3_chain.tgz ]]; do [[ -s $D/out/v3_failed.tgz ]] && { say "FAILED word by word on development pictures"; break; }; sleep 20; done; sleep 20
for f in /content /content/dev; do tar xzf /content/v3b.tgz -C $f 2>/dev/null; done
if [[ -s $D/out/v3_chain.tgz ]]; then
  cd $J && { bash colab/run_v3_test.sh || say "FAILED word by word on the test"; }
  cd $D && { bash colab/run_v3_objects.sh v3_objects_dev || say "FAILED objects, development"; }
  [[ -s $J/out/v3_test.tgz && -s $D/out/v3_objects_dev.tgz ]] && cd $J && { bash colab/run_v3_objects.sh v3_objects_test || say "FAILED objects, test"; }
fi
cd $J && bash colab/run_v2_test.sh || say "FAILED version two on the test"; say "NIGHT DONE"
