#!/usr/bin/env bash
# The whole final path on a fresh machine with COCO dev in place of test: setup, coco part, law part. Checkpoint parts are uploaded meanwhile.
cd "$(dirname "$0")/.."; mkdir -p results/logs data/cache/ckpt; say() { echo "$(date +%T) [full rehearsal] $*"; }
say setup; SETUP_ONLY=1 bash colab/run_retell_s4.sh > results/logs/setup.log 2>&1 || { say FAILED setup; tail -n 20 results/logs/setup.log; exit 1; }
join() { until cat /content/$1.part-* 2>/dev/null | sha256sum | grep -q ^$2; do sleep 5; done; cat /content/$1.part-* > data/cache/ckpt/retell_$3_lcr4_A.pt; }
say checkpoints; join cemplus 3980d04dc86177fb ours_cemplus; join b0plus 42d9406e026a51e5 b0plus_s4c
mkdir -p data/cache/learned; until cat /content/check.part-* 2>/dev/null | sha256sum | grep -q ^ab5cae5a39c08442; do sleep 5; done; cat /content/check.part-* > data/cache/learned/model.pt
until cat /content/tagger.part-* 2>/dev/null | sha256sum | grep -q ^bbf50a9b943b416b; do sleep 5; done; cat /content/tagger.part-* > data/cache/learned/tagger.pt
mkdir -p data/cache/learned/rival data/cache/learned/thing; until cat /content/rival.part-* 2>/dev/null | sha256sum | grep -q ^535c98b9e3322491; do sleep 5; done; cat /content/rival.part-* > data/cache/learned/rival/tagger.pt
python -c "import sys,hashlib,json; sys.path[:0]=['explore/combined']; import final; d=final.digest(); print('fingerprint',len(d),hashlib.sha256(json.dumps(sorted(d.items())).encode()).hexdigest()[:16])"
bash colab/run_final2.sh rehearsal && bash colab/run_final2.sh law_rehearsal && say ALL DONE || say FAILED
