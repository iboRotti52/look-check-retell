#!/usr/bin/env bash
# Direction Z on one L4/T4, in the colab/run_all.sh job directory, after its `dev` and `cocofit` parts. Safe to re-run: resumes claim by claim.
#   bash explore/zoom/run_zoom_t4.sh          # cocofit probes, fit, then dev once if the plan's stopping rule allows it
#   BS=16 ...                                 # smaller batches if less than about 8 GB is free
set -euo pipefail
cd "$(dirname "$0")/../.."; P=data/cache/pipeline; Z=explore/zoom; mkdir -p results/logs "$Z/out"; BS=${BS:-32}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "$(date +%T) $*"; }
need() { for f in "$@"; do [[ -s $f ]] || { echo "missing: $f" >&2; exit 1; }; done; }
inputs() { for s in "$@"; do need $P/A_${s}_lcr4{,_capsig,_cons}.json data/cache/blip/$s.f16.npy; done; }
need data/cache/ckpt/decoder_A.pt data/coco/karpathy_fit.json data/coco/chair_synonyms.txt
inputs cocofit0 cocofit1 cocofit2
pack() { tar -czf zoom_out.part $Z/out/*.json results/logs/zoom_*.log "$@" && mv zoom_out.part zoom_out.tgz; }
say tests; python -m pytest -q -p no:cacheprovider $Z/test_zoom.py | tail -n 2
say smoke; python $Z/coco_probe.py --split cocofit0 --limit 30 --bs "$BS" > results/logs/zoom_smoke.log 2>&1 || { tail -n 20 results/logs/zoom_smoke.log; exit 1; }
say "probes, cocofit"; python $Z/coco_probe.py --split cocofit0 cocofit1 cocofit2 --bs "$BS" 2>&1 | tee results/logs/zoom_probe_fit.log
say fit; python $Z/decide.py fit | tee results/logs/zoom_fit.log; pack $Z/out/zoom_cocofit?.json
python -c "import json,sys; sys.exit(not json.load(open('$Z/out/fit.json'))['dev_run'])" || { say "stopping rule: no dev run"; exit 0; }
[[ ${FIT_ONLY:-0} == 1 ]] && { say "ZOOM FIT DONE, dev not opened"; exit 0; }
[[ -s $Z/out/dev.json ]] && { say "dev already read"; exit 0; }
inputs cocodev0 cocodev1
say "probes, dev"; python $Z/coco_probe.py --split cocodev0 cocodev1 --bs "$BS" 2>&1 | tee results/logs/zoom_probe_dev.log
say "dev, once"; python $Z/decide.py dev | tee results/logs/zoom_dev.log
pack $P/coco_eval_cocodev?_Z-*.json $Z/out/controls
say "ZOOM DONE. Score with scripts/55 score --split dev and scripts/58."
