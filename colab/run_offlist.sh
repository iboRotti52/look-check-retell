#!/usr/bin/env bash
# Second claim stream (words outside our list) on cocofit, BLIP dev and GIT dev; three processes on one GPU. Fresh machine.
set -uo pipefail
cd "$(dirname "$0")/.."; mkdir -p results/logs out data/_r data/cache/{ckpt,owl}; export PYTHONPATH=$PWD/scripts; say() { echo "$(date +%T) [offlist] $*"; }
say setup; { nvidia-smi --query-gpu=name,memory.total --format=csv; pip install -q transformers==5.23.0 nltk pycocoevalcap pycocotools
  U=https://github.com/iboRotti52/look-check-retell/releases/download/data-v1
  for f in cache_ckpt cache_owl; do curl -fsSL -o data/_r/$f.tar $U/$f.tar & done; wait; for f in cache_ckpt cache_owl; do tar -xf data/_r/$f.tar -C data --skip-old-files; done
  python scripts/00_download.py; python scripts/55_coco_chair.py prepare --split fit; python scripts/55_coco_chair.py prepare --split dev; } > results/logs/offlist_setup.log 2>&1
head -n 2 results/logs/offlist_setup.log
say smoke; python explore/combined/offlist_extract.py --split cocofit0 --limit 6 > results/logs/offlist_smoke.log 2>&1 || { say FAILED smoke; tail -n 25 results/logs/offlist_smoke.log; exit 1; }
say extract; pids=()
for g in "cocofit0 cocodev0" "cocofit1 cocodev1 cocodev0-git" "cocofit2 cocodev1-git"; do n=${g%% *}; python explore/combined/offlist_extract.py --split $g > results/logs/offlist_$n.log 2>&1 & pids+=($!); done
ok=1; for p in "${pids[@]}"; do wait $p || ok=0; done; [[ $ok == 1 ]] || { say FAILED; tail -n 8 results/logs/offlist_coco*.log; }
tar -czf out/second.part explore/combined/out/offlist_*.json results/logs/offlist_*.log && mv out/second.part out/second.tgz; say DONE
