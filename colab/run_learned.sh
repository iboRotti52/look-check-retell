#!/usr/bin/env bash
# Learned Check: features of 12,000 train2014 images and of our own splits, then training. Uses the machine of the rehearsal.
set -uo pipefail
cd "$(dirname "$0")/.."; mkdir -p results/logs out data/cache/learned; [[ -s data/cache/learned/cocofit0.npz ]] || { ls /content/fit0.part-ac >/dev/null 2>&1 && cat /content/fit0.part-* > data/cache/learned/cocofit0.npz; }; export PYTHONPATH=$PWD/scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; say() { echo "$(date +%T) [learned] $*"; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [[ ! -s data/cache/ckpt/decoder_A.pt || ! -s data/cache/owl/class_queries_single.npy || ! -d data/nltk ]]; then
  say setup; mkdir -p data/_r data/cache/{ckpt,owl}; { pip install -q transformers==5.23.0 nltk pycocoevalcap pycocotools
  U=https://github.com/iboRotti52/look-check-retell/releases/download/data-v1; for f in cache_ckpt cache_owl; do curl -fsSL -o data/_r/$f.tar $U/$f.tar & done; wait
  for f in cache_ckpt cache_owl; do tar -xf data/_r/$f.tar -C data --skip-old-files; done; python scripts/00_download.py; } > results/logs/learned_setup.log 2>&1 || { say FAILED setup; tail -n 12 results/logs/learned_setup.log; exit 1; }
fi
say images; Z=data/coco/annotations_trainval2014.zip; [[ -s $Z ]] || { curl -fsSL -o $Z.part http://images.cocodataset.org/annotations/annotations_trainval2014.zip && mv $Z.part $Z; } || { say FAILED annotations; exit 1; }
python scripts/55_coco_chair.py prepare --split fit > results/logs/learned_fit.log 2>&1; python scripts/55_coco_chair.py prepare --split dev >> results/logs/learned_fit.log 2>&1
python -c "import sys; sys.path[:0]=['explore/learned']; import claim_features as extract; from lcr import cache; from concurrent.futures import ThreadPoolExecutor; r=extract.train_manifest(12000); list(ThreadPoolExecutor(32).map(lambda x: extract.train_image(x) and None, r)); print(len(r),'train images')" > results/logs/learned_train_images.log 2>&1 || { say FAILED images; tail -n 12 results/logs/learned_train_images.log; exit 1; }
tail -n 1 results/logs/learned_train_images.log; J=$(( $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1) / 8500 )); say "features, $J at a time"
one() { local n=$1; shift; python explore/learned/claim_features.py --split "$@" > results/logs/learned_$n.log 2>&1 || { echo "FAILED $n"; tail -n 12 results/logs/learned_$n.log; return 1; }; }; export -f one
{ for k in 0 1 2; do echo "own$k cocofit$k"; echo "t$k train --part $k 12"; done; for k in 0 1; do echo "dev$k cocodev$k"; echo "t$((k + 3)) train --part $((k + 3)) 12"; done; for k in 0 1 2; do echo "cfit$k cocofit$k --candidates"; done; for k in 0 1; do echo "cdev$k cocodev$k --candidates"; done; for k in 5 6 7 8 9 10 11; do echo "t$k train --part $k 12"; done; } | xargs -P ${JOBS:-$J} -I{} bash -c 'one {}'
say train; python explore/learned/train.py > results/logs/learned_training.log 2>&1 || { say FAILED training; tail -n 15 results/logs/learned_training.log; exit 1; }
cut -c1-200 results/logs/learned_training.log; tar -czf out/learned.part data/cache/learned/{scores.npz,model.pt,report.json} results/logs/learned_*.log && mv out/learned.part out/learned.tgz; sha256sum data/cache/learned/model.pt | cut -c1-16; say DONE
