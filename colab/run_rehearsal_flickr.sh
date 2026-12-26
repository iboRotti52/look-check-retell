#!/usr/bin/env bash
# The Flickr8k branch of run_final2.sh (test, git) on the validation images, without any score. After `run_final2.sh rehearsal`.
set -euo pipefail
cd "$(dirname "$0")/.."; mkdir -p results/logs out; export PYTHONPATH=$PWD/scripts; P=data/cache/pipeline; say() { echo "$(date +%T) [flickr rehearsal] $*"; }
set -E; trap 'say FAILED; tail -n 20 results/logs/flickr_*.log | cut -c1-300; tar -czf out/fail_flickr.tgz results/logs' ERR
run() { local l=results/logs/flickr_$1.log; shift; "$@" > "$l" 2>&1; }
say sam; run sam python -c "import _common; from lcr import config; from huggingface_hub import snapshot_download as d; d('facebook/sam-vit-base', allow_patterns=['*.json', '*.safetensors'])"
say features; run features python scripts/02_cache_features.py --splits validation
say records;  [[ -s $P/A_validation_lcr4.json ]] || run records python scripts/53_retell_eval.py records --split validation
say signals;  run signals python scripts/21_caption_signals.py --stems A_validation_lcr4
say samples;  run cons python scripts/32_check_consistency.py --stem A_validation_lcr4 --samples 50 --bs 8
say drafts;   run drafts python explore/external/drafts.py --split validation
say vqa;      run vqa python explore/evidence/t4_vqa_witness.py --stem A_validation-git_lcr4 --limit 100
say edits;    run zoomed python explore/combined/zoomed.py --split validation-git --limit 32
python - <<'P'
import json
d = json.load(open("explore/combined/out/zoomed_validation-git.json")); v = [x for q in d.values() for x in q.values()]
assert len(v) == 32 and all({"re_look", "re_ctrl", "plus_look", "plus_ctrl", "cut"} <= set(x) for x in v), (len(v), v[:1])
print("edits ok:", len(v), "claims")
c = json.load(open("data/cache/pipeline/A_validation-git_lcr4_cons.json")); x = [10 * s for q in c.values() for s in q["sample"].values()]
assert max(abs(a - round(a)) for a in x) > 1e-6; print("shares over 50 draws ok:", len(c), "images")
P
tar -czf out/logs.tgz results/logs explore/combined/out/zoomed_validation-git.json; say FLICKR DONE
