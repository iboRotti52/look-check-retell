#!/usr/bin/env bash
# A ready-made witness reads our final captions (explore/dalga2/ana/witness.py), on a fresh machine; needs only witness_job.tgz.
set -uo pipefail
cd "$(dirname "$0")/.."; export PYTHONPATH=$PWD/scripts; W=explore/dalga2/ana/witness.py; mkdir -p results/logs out data/coco/val2014; say() { echo "$(date +%T) [witness] $*"; }
run() { local n=$1; shift; say $n; "$@" > results/logs/witness_$n.log 2>&1 || { say "FAILED $n"; tail -n 14 results/logs/witness_$n.log; tar -czf out/f.part results/logs/witness_*.log && mv out/f.part out/witness_failed.tgz; exit 1; }; }
nvidia-smi -L; run pip pip install -q transformers==5.23.0 accelerate nltk
python -c "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen3-VL-8B-Instruct')" > results/logs/witness_model.log 2>&1 &
run flickr python scripts/00_download.py
run coco python - <<'P'
import concurrent.futures as c, json, sys, urllib.request
sys.path[:0] = ["."]
from lcr import coco
ids = [d["id"] for d in json.load(open("output/witness/items.json")) if d["set"] == "coco"]
def get(i):
    f = coco.row(i)["file"]; p = coco.IMAGES / f
    p.exists() or p.write_bytes(urllib.request.urlopen("http://images.cocodataset.org/val2014/" + f).read())
with c.ThreadPoolExecutor(16) as ex:
    list(ex.map(get, ids))
P
say model; wait; run try python $W ask 32; tail -n 2 results/logs/witness_try.log | cut -c1-300; run ask python $W ask
tar -czf out/w.part output/witness/answers.json results/logs/witness_*.log && mv out/w.part out/witness.tgz; say DONE
