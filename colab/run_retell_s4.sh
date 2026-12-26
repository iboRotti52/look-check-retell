#!/usr/bin/env bash
# Retell S4: the four pre-registered runs (docs/RETELL_S4_PROTOKOL.md) on one Colab T4/L4.
# Expects retell_s4_job.tgz (code + verified A_B_lcr4.json.gz) unpacked in the current directory.
set -euo pipefail
cd "$(dirname "$0")/.."; mkdir -p results/logs
nvidia-smi --query-gpu=name,memory.total --format=csv
pip install -q transformers==5.23.0 nltk pycocoevalcap pycocotools pytest
if [[ ! -s data/cache/blip/train.f16.npy ]]; then
  python - <<'P'
import concurrent.futures as c, json, subprocess, urllib.request, pathlib
d = pathlib.Path("data/_release"); d.mkdir(parents=True, exist_ok=True)
r = json.load(urllib.request.urlopen("https://api.github.com/repos/iboRotti52/look-check-retell/releases/tags/data-v1"))
skip = ("cache_look_e3.tar",)                      # attention-head cache: not read by Retell
get = lambda a: subprocess.run(["curl", "-fsSL", "-C", "-", "-o", str(d / a["name"]), a["browser_download_url"]], check=True)
with c.ThreadPoolExecutor(4) as ex:
    list(ex.map(get, [a for a in r["assets"] if a["name"] not in skip]))
P
  (cd data/_release && grep -v cache_look_e3 SHA256SUMS | sha256sum -c -)
  mkdir -p data/cache/blip
  for t in data/_release/cache_*.tar; do tar -xf "$t" -C data; done
  cat data/_release/cache_blip_train.f16.npy.part-* > data/cache/blip/train.f16.npy
  mv data/_release/cache_blip_validation.f16.npy data/cache/blip/validation.f16.npy
  rm -r data/_release
fi
# data-v1 holds the records from before the witness-box fix: use the verified file (script 06 checks its SHA-256)
gunzip -c A_B_lcr4.json.gz > data/cache/pipeline/A_B_lcr4.json
[[ -d data/flickr8k/data && -n $(ls data/nltk/corpora 2>/dev/null | grep wordnet) ]] || python scripts/00_download.py      # pictures and dictionaries; a half-finished setup repeats it
python scripts/06_train_retell.py --mode ours --attn lcr --preflight
[[ ${SETUP_ONLY:-0} == 1 ]] && exit 0
run() { local tag=$1; shift; echo "$(date +%T) start $tag"
  python scripts/06_train_retell.py --attn lcr --no-epoch-eval "$@" > "results/logs/retell_$tag.log" 2>&1
  echo "$(date +%T) done $tag"; }
run s4c_b0plus  --mode b0plus --tag s4c
run s4c_ours    --mode ours   --tag s4c
run s4cd_b0plus --mode b0plus --tag s4cd --img-drop 0.5
run s4cd_ours   --mode ours   --tag s4cd --img-drop 0.5
tar -czf retell_s4_out.tgz results/retell_*_s4c*_lcr4.json results/logs/retell_s4c*.log \
    data/cache/pipeline/retell_*_s4c*_outputs.json
echo ALL DONE
