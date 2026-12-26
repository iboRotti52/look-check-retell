#!/usr/bin/env bash
# The wide Check on a fresh machine: all of train2014 (13 GB zip), captions, features of the kept images, our own splits, training. Every part resumes.
set -uo pipefail
cd "$(dirname "$0")/.."; mkdir -p results/logs out data/coco data/cache/learned; export PYTHONPATH=$PWD/scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=3; N=16; say() { echo "$(date +%T) [wide] $*"; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [[ ! -s data/cache/ckpt/decoder_A.pt || ! -s data/cache/owl/class_queries_single.npy || ! -d data/nltk ]]; then
  say setup; mkdir -p data/_r data/cache/{ckpt,owl}; { pip install -q transformers==5.23.0 nltk pycocoevalcap pycocotools
  U=https://github.com/iboRotti52/look-check-retell/releases/download/data-v1; for f in cache_ckpt cache_owl; do curl -fsSL -o data/_r/$f.tar $U/$f.tar & done; wait
  for f in cache_ckpt cache_owl; do tar -xf data/_r/$f.tar -C data --skip-old-files; done; python scripts/00_download.py; } > results/logs/wide_setup.log 2>&1 || { say FAILED setup; tail -n 12 results/logs/wide_setup.log; exit 1; }
fi
say images; fast() { [[ -s $1 ]] && return; local n k i p=(); n=$(curl -fsI "$2" | grep -i '^content-length' | tr -dc 0-9); k=$(( n / 16 + 1 )); for i in $(seq 10 25); do curl -fsS --retry 5 -r $(( (i - 10) * k ))-$(( (i - 9) * k - 1 )) -o "$1.p$i" "$2" & p+=($!); done; for i in "${p[@]}"; do wait "$i" || return 1; done
  cat "$1".p?? > "$1.part" && rm "$1".p?? && [[ $(wc -c < "$1.part") -eq $n ]] && mv "$1.part" "$1"; }      # 16 connections: 13 GB in a minute instead of a quarter of an hour
get() { [[ -s $1 ]] || { curl -fsSL --retry 5 -o $1.part $2 && mv $1.part $1; }; }
get data/coco/annotations_trainval2014.zip http://images.cocodataset.org/annotations/annotations_trainval2014.zip || { say FAILED annotations; exit 1; }
if [[ $(ls data/coco/train2014 2>/dev/null | wc -l) -lt 82783 ]]; then fast data/coco/train2014.zip http://images.cocodataset.org/zips/train2014.zip && unzip -qn data/coco/train2014.zip -d data/coco && rm data/coco/train2014.zip || { say FAILED zip; exit 1; }; fi
for s in fit dev; do python scripts/55_coco_chair.py prepare --split $s >> results/logs/wide_prepare.log 2>&1 || { say FAILED prepare $s; tail -n 8 results/logs/wide_prepare.log; exit 1; }; done
python -c "import sys; sys.path[:0]=['explore/learned']; import claim_features as c; print(len(c.train_manifest(82783)))" > results/logs/wide_manifest.log 2>&1 || { say FAILED manifest; tail -n 8 results/logs/wide_manifest.log; exit 1; }
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1); one() { local n=$1; shift; "$@" > results/logs/wide_$n.log 2>&1 || { echo "FAILED $n"; tail -n 10 results/logs/wide_$n.log; return 1; }; }; export -f one
J=$(( MEM / 6000 )); [[ $J -le 6 ]] || J=6; say "region eye, $J at a time"; seq 0 7 | xargs -P $J -I{} bash -c "one probe{} python explore/learned/region_probe.py extract --part {} 8"
ls data/cache/learned/probe_?of8.npz | wc -l | grep -qx 8 && one probe_train python explore/learned/region_probe.py train && one probe_apply python explore/learned/region_probe.py apply --split cocofit0 cocofit1 cocofit2 cocodev0 cocodev1 || { say FAILED region eye; exit 1; }
cat results/logs/wide_probe_train.log | tail -n 4; for s in fit dev; do tar -czf out/probe_$s.part data/cache/learned/probe_own_coco$s?.npz && mv out/probe_$s.part out/probe_$s.tgz; done; tar -czf out/probe.part data/cache/learned/probe.pt explore/learned/region_probe.json && mv out/probe.part out/probe.tgz
J=$(( MEM / 7000 )); [[ $J -le 6 ]] || J=6; say "captions, $J at a time"; seq 0 $((N - 1)) | xargs -P $J -I{} bash -c "one cap{} python explore/learned/universal.py captions --part {} $N --bs 32"
ls data/cache/learned/u_captions_*of$N.json | wc -l | grep -qx $N || { say FAILED captions are missing; exit 1; }
tar -czf out/u_captions.part data/cache/learned/u_captions_*.json && mv out/u_captions.part out/u_captions.tgz
J=$(( MEM / 8500 )); [[ $J -le 6 ]] || J=6; say "features, $J at a time"
{ for k in 0 1 2; do echo "own$k own --split cocofit$k"; done; for k in 0 1; do echo "dev$k own --split cocodev$k"; done; for k in $(seq 0 $((N - 1))); do echo "feat$k features --part $k $N"; done; } | xargs -P $J -L 1 bash -c 'n=$0; one $n python explore/learned/universal.py "$@"'
ls data/cache/learned/u_train_*of$N.npz | wc -l | grep -qx $N || { say FAILED features are missing; exit 1; }
say train; python explore/learned/u_train.py > results/logs/wide_train.log 2>&1 || { say FAILED train; tail -n 15 results/logs/wide_train.log; exit 1; }
cut -c1-300 results/logs/wide_train.log; tar -czf out/wide.part data/cache/learned/{u_model.pt,u_scores.npz} explore/learned/u_report.json results/logs/wide_*.log && mv out/wide.part out/wide.tgz; sha256sum data/cache/learned/u_model.pt | cut -c1-16; say DONE
