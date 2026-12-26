#!/usr/bin/env bash
# First the word-by-word chain on development pictures (/content/dev/job), then the paused test of version two goes on where it stopped.
set -uo pipefail
say() { echo "$(date +%T) [night] $*"; }
tar xzf /content/v2d.tgz -C /content/dev 2>/dev/null; tar xzf /content/v3.tgz -C /content/dev 2>/dev/null; mkdir -p /content/dev/job/out; (cd /content/dev/job && bash colab/run_v3.sh) || say "FAILED word by word"
cd /content/job && bash colab/run_v2_test.sh || say "FAILED version two on the test"; say "NIGHT DONE"
