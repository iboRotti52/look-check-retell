#!/usr/bin/env bash
# Version two on development pictures (explore/v2). Fresh machine: exam package, then v2.tgz over it. Order: gap repair, taught captioner, small witnesses. Every stage resumes; an archive after each.
#   bash colab/run_v2.sh [infill] [teach] [both] [small]      # both: the taught captioner (NAME, default dpo) with the whole chain
set -uo pipefail
cd "$(dirname "$0")/.."; export PYTHONPATH=$PWD/scripts OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; O=output/witness/v2; mkdir -p results/logs out data/coco/val2014 $O; say() { echo "$(date +%T) [v2] $*"; }
fail() { say "FAILED $1"; tail -qn 8 results/logs/v2_$1*.log | cut -c1-300; tar -czf out/f.part results/logs/v2_*.log && mv out/f.part out/v2_failed.tgz; exit 1; }
one() { local n=$1; shift; say $n; "$@" > results/logs/v2_$n.log 2>&1 || fail $n; }
parts() { local n=$1 k=$2 p=() ok=1; shift 2; say "$n, $k at a time"; for ((j = 0; j < k; j++)); do "$@" --part $j/$k > results/logs/v2_$n$j.log 2>&1 & p+=($!); done; for q in "${p[@]}"; do wait $q || ok=0; done; [[ $ok == 1 ]] || fail $n; }
say setup; for k in 1 2 3; do SETUP_ONLY=1 bash colab/run_retell_s4.sh > results/logs/v2_setup.log 2>&1 && break; [[ $k -lt 3 ]] || fail setup; sleep 15; done
one images python - <<'P'
import concurrent.futures as c, json, sys, time, urllib.request
sys.path[:0] = ["."]
from lcr import coco
ids = {i for v in json.load(open("output/witness/chain/items.json")).values() for i in v if i.startswith("coco")} | {p["image"] for p in json.load(open("output/witness/people/pieces.json"))}
def get(i):
    f = coco.row(i)["file"]; p = coco.IMAGES / f
    for k in range(4):
        if p.exists(): return
        try: t = p.with_suffix(".part"); t.write_bytes(urllib.request.urlopen("http://images.cocodataset.org/val2014/" + f, timeout=60).read()); t.rename(p)
        except Exception: time.sleep(2 + 3 * k)
    assert p.exists(), f
with c.ThreadPoolExecutor(24) as ex: list(ex.map(get, sorted(ids)))
P
G=$(( $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1) / 39000 )); [[ $G -ge 1 ]] || G=1; T=explore/v2/teach.py
pack() { tar -czf out/v.part "${@:2}" $(ls results/logs/v2_*.log) && mv out/v.part out/v2_$1.tgz; }
for t in "${@:-infill teach both small}"; do for w in $t; do case $w in
  infill) parts infill $G python explore/v2/infill.py --names validation validation-git cocodev0 cocodev1; pack infill $O/infill_*.json ;;
  teach) parts sample $((G * 2)) python $T sample; parts ask $G python $T ask; one dpo python $T train --name dpo; one dpo3 python $T train --name dpo3 --beta .3; one human python $T train --name human --how human; for n in A dpo dpo3 human; do one draft_$n python $T draft --name $n; done; pack teach $O/teach_*.json $O/draft_*.json data/cache/ckpt/teach_*.pt ;;
  both) n=${NAME:-dpo}; one items_$n python explore/v2/taught.py items --name $n; for q in doubt write believe infill; do k=$G; [[ $q == write ]] && k=$((G * 2)); parts both_$q $k python explore/v2/taught.py $q --name $n; done; pack both_$n output/witness/chain_$n/*.json output/witness/v2_$n/*.json ;;
  small) one small python explore/v2/small.py ask; pack small $O/small_*.json ;;
esac; done; done; say DONE
