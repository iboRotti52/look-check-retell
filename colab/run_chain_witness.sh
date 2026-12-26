#!/usr/bin/env bash
# The plain chain with the ready-made witness on development captions (explore/learned/witness_system.py): exam package unpacked in /content/job, then witness2.tgz over it.
set -uo pipefail
cd "$(dirname "$0")/.."; export PYTHONPATH=$PWD/scripts OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; X=explore/learned/witness_system.py; O=output/witness/chain; mkdir -p results/logs out data/coco/val2014 $O; say() { echo "$(date +%T) [chain] $*"; }
fail() { say "FAILED $1"; tail -n 14 results/logs/chain_$1*.log | cut -c1-300; tar -czf out/f.part results/logs/chain_*.log $O && mv out/f.part out/chain_failed.tgz; exit 1; }
parts() { local n=$1 k=$2 p=(); for ((j = 0; j < k; j++)); do python $X $n --part $j/$k > results/logs/chain_$n$j.log 2>&1 & p+=($!); done; for q in "${p[@]}"; do wait $q || fail $n; done; }
say setup; (for k in 1 2 3; do SETUP_ONLY=1 bash colab/run_retell_s4.sh > results/logs/chain_setup.log 2>&1 && exit 0; sleep 10; done; exit 1) & s=$!
python - > results/logs/chain_images.log 2>&1 <<'P' || fail images
import concurrent.futures as c, json, sys, time, urllib.request
sys.path[:0] = ["."]
from lcr import coco
ids = sorted({i for v in json.load(open("output/witness/chain/items.json")).values() for i in v if i.startswith("coco")})
def get(i):
    f = coco.row(i)["file"]; p = coco.IMAGES / f
    for k in range(4):
        if p.exists(): return
        try: t = p.with_suffix(".part"); t.write_bytes(urllib.request.urlopen("http://images.cocodataset.org/val2014/" + f, timeout=60).read()); t.rename(p)
        except Exception: time.sleep(2 + 3 * k)
    assert p.exists(), f
with c.ThreadPoolExecutor(24) as ex:
    list(ex.map(get, ids))
P
G=$(( $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1) / 26000 )); [[ $G -ge 1 ]] || G=1
wait $s || fail setup; say "doubt, $G at a time"; parts doubt $G; say write; parts write $((G * 2)); say believe; parts believe $G; tar -czf out/c.part $O results/logs/chain_*.log && mv out/c.part out/chain.tgz; say direct; parts direct $G; tar -czf out/c.part $O/direct*.json && mv out/c.part out/chain_direct.tgz; say DONE
