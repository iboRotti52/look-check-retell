#!/usr/bin/env bash
# COCO CHAIR evaluation (H1b, scripts/55_coco_chair.py) on one Colab T4. Safe to re-run: finished parts are skipped.
#   SPLIT=dev  bash colab/run_coco.sh                 # default: 2,000 Karpathy val images, method selection
#   SPLIT=test PREP_ONLY=1 bash colab/run_coco.sh     # 5,000 Karpathy test images, only stages that show no result
#   SPLIT=test bash colab/run_coco.sh                 # the one final run; needs results/retell_frozen.json
#   SHARDS="0"                                        # first 1,000 images of the split only
#   NAMES="b0plus_s4c_lcr4 ours_s4c_lcr4"             # trained pathways; default all S4 ones found, NAMES="" = none
#   REFERENCE="LCR-G"                                 # further systems to take paired differences against
#   JOBS=1                                            # if the GPU or RAM runs out of memory
# Run it where colab/run_retell_s4.sh ran: the caches, decoder_A.pt and pathway checkpoints are then in place. On a
# fresh machine it fetches the caches from the data-v1 release; copy data/cache/ckpt/retell_*_A.{pt,json} there first.
# Needs lcr/, scripts/, results/*.json (with retell_trust.json); data/coco/karpathy_{dev,test}.json save a 240 MB download.
set -euo pipefail
cd "$(dirname "$0")/.."; mkdir -p results/logs data/cache/{ckpt,blip,owl,pipeline}
SPLIT=${SPLIT:-dev}; JOBS=${JOBS:-2}
case $SPLIT in
  dev)  PRE=cocodev; SHARDS=${SHARDS:-0 1} ;;
  fit)  PRE=cocofit; SHARDS=${SHARDS:-0 1 2}; PREP_ONLY=1 ;;     # gates are fitted here, no system is run
  test) PRE=coco;    SHARDS=${SHARDS:-0 1 2 3 4} ;;
  *) echo "SPLIT must be dev, fit or test" >&2; exit 1 ;;
esac
if [[ $SPLIT == test && ${PREP_ONLY:-0} != 1 && ! -e results/retell_frozen.json ]]; then
  echo "test is read once, after the method is frozen in results/retell_frozen.json; until then use PREP_ONLY=1" >&2; exit 1
fi
LOG=results/logs/coco_$SPLIT
if [[ -z ${NAMES+x} ]]; then
  NAMES=$(cd data/cache/ckpt && ls | sed -n 's/^retell_\(.*_lcr4\)_A\.pt$/\1/p' | tr '\n' ' ')
fi
nvidia-smi --query-gpu=name,memory.total --format=csv
[[ -s results/retell_trust.json ]] || { echo "results/retell_trust.json is missing" >&2; exit 1; }
for n in $NAMES; do [[ -s data/cache/ckpt/retell_${n}_A.pt ]] || { echo "no checkpoint for $n" >&2; exit 1; }; done
echo "split: $SPLIT | shards: $SHARDS | trained pathways: ${NAMES:-none}"
pip install -q transformers==5.23.0 nltk pycocoevalcap pycocotools

# frozen inputs: decoder A, calibrated detector queries, Flickr8k train features ('average image' of scripts/21)
if [[ ! -s data/cache/ckpt/decoder_A.pt || ! -s data/cache/owl/class_queries_single.npy || ! -s data/cache/blip/train.f16.npy ]]; then
  R=data/_release_coco; mkdir -p "$R"; URL=https://github.com/iboRotti52/look-check-retell/releases/download/data-v1
  printf '%s\n' SHA256SUMS cache_ckpt.tar cache_owl.tar cache_blip_train.f16.npy.part-a{a,b,c} |
    xargs -P 4 -I{} curl -fsSL -C - -o "$R/{}" "$URL/{}"
  (cd "$R" && sha256sum --ignore-missing -c SHA256SUMS)
  tar -xf "$R/cache_ckpt.tar" -C data --skip-old-files; tar -xf "$R/cache_owl.tar" -C data --skip-old-files
  [[ -s data/cache/blip/train.f16.npy ]] || cat "$R"/cache_blip_train.f16.npy.part-* > data/cache/blip/train.f16.npy
  rm -r "$R"
fi
[[ -d data/flickr8k/data && -d data/nltk ]] || python scripts/00_download.py

T0=$SECONDS
say() { echo "$(date +%T) +$(( (SECONDS - T0) / 60 )) min  $*"; }
coco() { local log=$1; shift; python scripts/55_coco_chair.py "$@" --split "$SPLIT" > "${LOG}_$log.log" 2>&1 || { echo "FAILED: $* (see ${LOG}_$log.log)" >&2; tail -n 20 "${LOG}_$log.log" >&2; return 1; }; }
per_shard() {                       # one process per shard, JOBS at a time; shards share nothing but read-only files
  export -f coco; export LOG SPLIT
  printf '%s\n' $SHARDS | xargs -P "$JOBS" -I{} bash -c "coco $1_{} $1 --shards {}"
}

say prepare;  coco prepare prepare --shards $SHARDS; head -n 1 "${LOG}_prepare.log"
say features                        # BLIP and OWLv2 at the same time: image preprocessing is CPU-bound in both
coco blip features --what blip --shards $SHARDS & blip=$!
coco owl  features --what owl  --shards $SHARDS & owl=$!
ok=1; wait $blip || ok=0; wait $owl || ok=0
if [[ $ok == 0 ]]; then exit 1; fi
say records;  per_shard records
say signals;  coco signals signals --shards $SHARDS
# PREP_ONLY=1: stop before any system is run or scored (test is evaluated only after the method is frozen)
if [[ ${PREP_ONLY:-0} == 1 ]]; then say PREP DONE; exit 0; fi
say guided;   per_shard guided
if [[ -n ${NAMES// /} ]]; then say trained; coco trained trained --names $NAMES --shards $SHARDS; fi
say score;    coco score score --shards $SHARDS --reference ${REFERENCE:-}; cat "${LOG}_score.log"
tar -czf "coco_${SPLIT}_out.tgz" results/coco_chair_*.json "$LOG"_*.log \
    data/cache/pipeline/A_"$PRE"[0-9]_lcr4*.json data/cache/pipeline/coco_eval_"$PRE"[0-9]_*.json
say ALL DONE
