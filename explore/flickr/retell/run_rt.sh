#!/usr/bin/env bash
# Trained Retell, two answers at one place (NOT.md), on a fresh L4 in /content/job. Needs in /content: exam_job.tgz (unpacked: job/), flickr_job.tgz, retell_two_job.tgz, tagger.part-*; cemplus.part-* only for the last target.
#   cd /content && tar xzf exam_job.tgz && cd job && tar xzf ../retell_two_job.tgz && bash explore/flickr/retell/run_rt.sh setup && bash explore/flickr/retell/run_rt.sh two
#   bash explore/flickr/retell/run_rt.sh setup      # release data, weights, COCO dev pictures
#   bash explore/flickr/retell/run_rt.sh two        # eye on half B, places, one training, texts -> out/retell_two.tgz
#   bash explore/flickr/retell/run_rt.sh cemplus    # optional second row: CEM+ on the same words -> out/retell_cemplus.tgz
# Finished parts are not repeated. No test data is read.
set -uo pipefail
cd "$(dirname "$0")/../../.."; W=${1:?target}; export PYTHONPATH=$PWD/scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4; mkdir -p results/logs out data/cache/ckpt data/cache/learned; F=explore/flickr/retell; L=data/cache/learned; STEMS="cocodev0 cocodev1 cocodev0-git cocodev1-git validation validation-git"
say() { echo "$(date +%T) [rt $W] $*"; }
run() { local l=results/logs/rt_$1.log; shift; say "$l"; "$@" > "$l" 2>&1 || { say "FAILED $l"; tail -n 15 "$l"; exit 1; }; }
join() { [[ -s $3 ]] || { until cat /content/$1.part-* 2>/dev/null | sha256sum | grep -q "^$2"; do sleep 5; done; cat /content/$1.part-* > "$3"; }; }
case $W in
  setup)
    SETUP_ONLY=1 run setup bash colab/run_retell_s4.sh
    tar xzf /content/flickr_job.tgz && tar xzf /content/retell_two_job.tgz      # after the release files, whose drafts are older
    join tagger bbf50a9b943b416b $L/tagger.pt
    run fetch python -c "
import sys; sys.path[:0]=['explore/combined','.']
import named
from lcr import coco, cache
coco.register(); coco.IMAGES.mkdir(parents=True, exist_ok=True); named.fetch([i for s in ('cocodev0','cocodev1','cocodev0-git','cocodev1-git') for i in cache.load_json(f'explore/combined/out/sys_{s}.json')['doubted']])" ;;
  two)
    [[ -s $L/tag_B.npz ]] || run eye python explore/learned/tagger.py apply --split B
    [[ -s $L/rt2_places.pt ]] || run places python $F/rt.py places
    [[ -s data/cache/ckpt/retell_two.pt ]] || run train python $F/rt.py train; tail -n 6 results/logs/rt_train.log
    run write python $F/rt.py write --stems $STEMS; grep "{" results/logs/rt_write.log
    tar -czf out/two.part $F/out/two_*.json $F/two_report.json data/cache/ckpt/retell_two.pt $L/tag_B.npz results/logs/rt_*.log && mv out/two.part out/retell_two.tgz ;;
  cemplus) join cemplus 3980d04dc86177fb data/cache/ckpt/retell_ours_cemplus_lcr4_A.pt; run cemplus python $F/rt.py cemplus --stems $STEMS; grep "CEM+" results/logs/rt_cemplus.log; tar -czf out/cemplus.part $F/out/cemplus_*.json results/logs/rt_cemplus.log && mv out/cemplus.part out/retell_cemplus.tgz ;;
  *) echo "unknown target $W" >&2; exit 1 ;;
esac
say DONE
