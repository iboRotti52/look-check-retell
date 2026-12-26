#!/usr/bin/env bash
# The one clean-witness trial on a fresh machine: needs the records of cocofit, cocodev and cocodev-git in data/cache/pipeline.
cd "$(dirname "$0")/.."; mkdir -p results/logs out; export PYTHONPATH=$PWD/scripts; say() { echo "$(date +%T) [siglip] $*"; }
say start; { pip install -q transformers==5.23.0 nltk pycocoevalcap pycocotools sentencepiece && python scripts/00_download.py && python scripts/55_coco_chair.py prepare --split fit && python scripts/55_coco_chair.py prepare --split dev \
  && python explore/witness/siglip.py extract --stems A_cocofit{0,1,2}_lcr4 A_cocodev{0,1}_lcr4 A_cocodev{0,1}-git_lcr4; } > results/logs/siglip.log 2>&1 \
  && tar -czf out/external.tgz results/logs/siglip.log data/cache/pipeline/*_siglip.json && say done || { say FAILED; tail -n 15 results/logs/siglip.log; tar -czf out/fail_siglip.tgz results/logs/siglip.log; }
