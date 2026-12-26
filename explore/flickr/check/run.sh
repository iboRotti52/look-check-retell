#!/usr/bin/env bash
# The second Flickr8k eye (explore/flickr/check/fliceye.py) in the folder where colab/run_flickr_eye.sh has run (/content/job), or on a fresh machine with exam_job.tgz + flickr_job.tgz there.
#   tar xzf /content/check_job.tgz -C /content/job && bash /content/job/explore/flickr/check/run.sh [v2|plain ...]      # -> out/fliceye_<arm>.tgz; resumes
set -uo pipefail
cd "$(dirname "$0")/../../.."; export PYTHONPATH=$PWD/scripts OMP_NUM_THREADS=4; mkdir -p results/logs out data/cache/learned/curve; say() { echo "$(date +%T) [fliceye] $*"; }; X=explore/flickr/check/fliceye.py; D=data/cache/learned/curve
if [[ ! -s data/cache/ckpt/decoder_A.pt || ! -d data/flickr8k/data ]]; then
  say setup; SETUP_ONLY=1 bash colab/run_retell_s4.sh > results/logs/setup.log 2>&1 || { say FAILED setup; tail -n 15 results/logs/setup.log; exit 1; }
  tar xzf /content/flickr_job.tgz; tar xzf /content/check_job.tgz
fi
for a in "${@:-v2}"; do
  for t in train apply system; do
    [[ $t == train && -s $D/fliceye_$a/done ]] && continue; [[ $t == system && $a == plain ]] && continue
    say $a $t; python $X $t $a > results/logs/fliceye_${a}_$t.log 2>&1 || { say "FAILED $a $t"; tail -n 14 results/logs/fliceye_${a}_$t.log; exit 1; }
    [[ $t == train ]] && date > $D/fliceye_$a/done; grep -h "img/s" results/logs/fliceye_${a}_train.log | tail -n 1
  done
  O=; [[ -d $D/out_fliceye_$a ]] && O=$D/out_fliceye_$a
  tar -czf out/f.part $D/fliceye_$a/tag_*.npz $D/fliceye_$a/tagger.pt $O results/logs/fliceye_${a}_*.log && mv out/f.part out/fliceye_$a.tgz; say "$a -> out/fliceye_$a.tgz"
done; say DONE
