#!/usr/bin/env bash
# The word and action eye continued on Flickr8k (explore/learned/home_words.py), on a fresh machine: exam package + home_words_parts.tgz, weights as parts in /content.
set -uo pipefail
cd "$(dirname "$0")/.."; export PYTHONPATH=$PWD/scripts OMP_NUM_THREADS=4; L=data/cache/learned; mkdir -p results/logs out $L/rival; say() { echo "$(date +%T) [home words] $*"; }; X=explore/learned/home_words.py
join() { until cat /content/$1.part-* 2>/dev/null | sha256sum | grep -q ^$2; do say "waiting for $1"; sleep 5; done; cat /content/$1.part-* > $3; }
say setup; for k in 1 2 3; do SETUP_ONLY=1 bash colab/run_retell_s4.sh > results/logs/setup.log 2>&1 && break; tail -n 5 results/logs/setup.log; [[ $k -lt 3 ]] || { say FAILED setup; exit 1; }; sleep 20; done
say weights; join rival 535c98b9e3322491 $L/rival/tagger.pt; tar xzf /content/home_words_parts.tgz
pack() { tar -czf out/h.part $(ls $L/own/words/tagger.pt $L/own/words/*.npz explore/learned/home_words.json explore/combined/out/own_words/*.json results/logs/home_*.log 2>/dev/null) && mv out/h.part out/$1.tgz; }
run() { say $1; python $X "$@" > results/logs/home_$1.log 2>&1 || { say "FAILED $1"; tail -n 14 results/logs/home_$1.log; tar -czf out/f.part results/logs/home_*.log && mv out/f.part out/home_failed.tgz; exit 1; }; }
run train; grep -E "held-out|_loss|auroc|GATE" results/logs/home_train.log; pack home_eye; run apply --split validation; run verbs --split validation; pack home_words; say DONE
