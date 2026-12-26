#!/usr/bin/env bash
# On the machine of the test, between its parts: the gap repair on development pictures, in a folder of its own (/content/dev/job) so that nothing of the frozen run is touched. Then the witness step of the test goes on.
set -uo pipefail
J=/content/job; D=/content/dev/job; say() { echo "$(date +%T) [dev] $*"; }
if [[ -s $J/out/exam_flickr.tgz ]]; then
  mkdir -p $D; (cd $J && tar -c --exclude=./data --exclude=./out --exclude=./output --exclude=./results/logs .) | tar -x -C $D; ln -sfn $J/data $D/data; tar xzf /content/v2c.tgz -C /content/dev; cd $D; mkdir -p results/logs out output/witness/v2; export PYTHONPATH=$PWD/scripts OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; say images
  python - <<'P'
import concurrent.futures as c, json, sys, time, urllib.request
sys.path[:0] = ["."]
from lcr import coco
def get(i):
    f = coco.row(i)["file"]; p = coco.IMAGES / f
    for k in range(4):
        if p.exists(): return
        try: t = p.with_suffix(".part"); t.write_bytes(urllib.request.urlopen("http://images.cocodataset.org/val2014/" + f, timeout=60).read()); t.rename(p)
        except Exception: time.sleep(2 + 3 * k)
    assert p.exists(), f
with c.ThreadPoolExecutor(24) as ex: list(ex.map(get, json.load(open("output/witness/chain/items.json"))["cocodev1"]))
P
  cp /content/keep/infill_*.json output/witness/v2/; say "gap repair on validation-git and cocodev1"; python explore/v2/infill.py --names validation-git cocodev1 > results/logs/v2_infill2.log 2>&1 && say gap repair done || { say FAILED infill2; tail -n 6 results/logs/v2_infill2.log | cut -c1-300; }
  tar -czf out/i.part output/witness/v2 results/logs/v2_infill2.log && mv out/i.part $J/out/v2_infill2.tgz
fi
[[ -e /content/nowitness ]] || { cd $J && say "witness step of the test" && bash colab/run_exam.sh witness; }
