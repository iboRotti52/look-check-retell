#!/usr/bin/env bash
# The witness against people's marks (explore/dalga2/ana/witness_people.py), after the chain job on the same machine.
set -uo pipefail
cd "$(dirname "$0")/.."; export PYTHONPATH=$PWD/scripts OMP_NUM_THREADS=2; X=explore/dalga2/ana/witness_people.py; mkdir -p results/logs out; say() { echo "$(date +%T) [people] $*"; }
while pgrep -f colab/run_chain_witness.sh > /dev/null; do sleep 5; done; say images
python - <<'P' || { say FAILED images; exit 1; }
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
with c.ThreadPoolExecutor(24) as ex:
    list(ex.map(get, sorted({p["image"] for p in json.load(open("output/witness/people/pieces.json"))})))
P
G=$(( $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1) / 26000 )); [[ $G -ge 1 ]] || G=1; say "ask, $G at a time"; p=(); for ((j = 0; j < G; j++)); do python $X ask $j/$G > results/logs/people_$j.log 2>&1 & p+=($!); done
ok=1; for q in "${p[@]}"; do wait $q || ok=0; done; tar -czf out/p.part output/witness/people/wrong_*.json results/logs/people_*.log; [[ $ok == 1 ]] && mv out/p.part out/people.tgz || { say FAILED; tail -n 12 results/logs/people_0.log; mv out/p.part out/people_failed.tgz; }; say DONE
