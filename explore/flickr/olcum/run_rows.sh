#!/usr/bin/env bash
# Flickr8k validation captions of the trained rows (B0+, CEM+ and its masked/false/reverse conditions) + METEOR/SPICE of every row. Any GPU, L4: about 15-20 minutes after setup (not timed there).
# In /content/job: exam_job.tgz unpacked, then rows_job.tgz; in /content: b0plus.part-*, cemplus.part-* (output/colab_retell/parts).
#   bash explore/flickr/olcum/run_rows.sh      # -> out/flickr_rows.tgz; resumes
set -uo pipefail
command -v nvidia-smi > /dev/null || { echo "GPU machine only" >&2; exit 1; }
cd "$(dirname "$0")/../../.."; export PYTHONPATH=$PWD/scripts OMP_NUM_THREADS=4; mkdir -p results/logs out data/cache/ckpt; P=data/cache/pipeline; X=explore/flickr/olcum; say() { echo "$(date +%T) [rows] $*"; }
run() { local l=results/logs/rows_$1.log; shift; "$@" > "$l" 2>&1 || { say "FAILED $l"; tail -n 15 "$l"; exit 1; }; }
cp $P/A_validation_lcr4.json out/records.json; say setup; [[ -s data/cache/blip/validation.f16.npy ]] || { SETUP_ONLY=1 run setup bash colab/run_retell_s4.sh; }
cp out/records.json $P/A_validation_lcr4.json      # the release holds an older pipeline: use the uploaded records
join() { [[ -s $3 ]] || cat /content/$1.part-* > $3; sha256sum $3 | grep -q ^$2 || { say "FAILED sha256 of $3"; exit 1; }; }
join b0plus 42d9406e026a51e5 data/cache/ckpt/retell_b0plus_s4c_lcr4_A.pt; join cemplus 3980d04dc86177fb data/cache/ckpt/retell_ours_cemplus_lcr4_A.pt
run features python scripts/02_cache_features.py --splits validation      # skips what the release already has
for n in b0plus_s4c_lcr4 ours_cemplus_lcr4; do f=$P/retell_eval_validation_$n; last=$f.json; [[ $n == ours* ]] && last="$f@reverse.json"
  [[ -s $last ]] || { rm -f $f.json $f@*.json; say "$n"; run $n python scripts/53_retell_eval.py trained --split validation --name $n; }; done
pack() { tar -czf out/f.part $P/retell_eval_validation_*.json $X/out/metrics.json results/logs/rows_*.log 2>/dev/null; mv out/f.part out/flickr_rows.tgz; }; pack
say metrics; command -v java > /dev/null || { apt-get -qq update && apt-get -qq install -y openjdk-11-jre-headless; } > results/logs/rows_java.log 2>&1
run metrics python $X/metrics.py; pack; say DONE
