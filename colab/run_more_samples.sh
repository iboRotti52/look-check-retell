#!/usr/bin/env bash
# 100 draws per cocofit image for explore/combined/more_samples.py. Fresh machine; needs the cocofit records in data/cache/pipeline.
set -euo pipefail
cd "$(dirname "$0")/.."; mkdir -p results/logs out; export PYTHONPATH=$PWD/scripts; say() { echo "$(date +%T) [samples] $*"; }
trap 'say FAILED; tail -n 20 results/logs/samples_*.log | cut -c1-300; tar -czf out/fail_samples.tgz results/logs' ERR
say setup; { nvidia-smi --query-gpu=name,memory.total --format=csv; pip install -q transformers==5.23.0 nltk pycocoevalcap pycocotools; mkdir -p data/cache/ckpt data/_r
  U=https://github.com/iboRotti52/look-check-retell/releases/download/data-v1; curl -fsSL -o data/_r/c.tar $U/cache_ckpt.tar; tar -xf data/_r/c.tar -C data --skip-old-files; [[ -d data/flickr8k/data && -d data/nltk ]] || python scripts/00_download.py
  python scripts/55_coco_chair.py prepare --split fit; python scripts/55_coco_chair.py features --split fit --what blip; } > results/logs/samples_setup.log 2>&1
for k in 0 1 2; do say "cocofit$k"; python scripts/32_check_consistency.py --stem A_cocofit${k}_lcr4 --samples 100 --tag 100 --bs ${BS:-4} > results/logs/samples_$k.log 2>&1; done
tar -czf out/external.tgz data/cache/pipeline/A_cocofit*_lcr4_cons100.json results/logs/samples_*.log; say DONE
