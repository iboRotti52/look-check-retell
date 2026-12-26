#!/usr/bin/env bash
# The order of the proposal, word by word (explore/v3/placed.py), on development pictures. In the folder where version two ran on development pictures (its images are there). Every step resumes.
set -uo pipefail
cd "$(dirname "$0")/.."; export PYTHONPATH=$PWD/scripts OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; X=explore/v3/placed.py; C=output/witness/chain_placed; mkdir -p results/logs out $C output/witness/v2_placed; say() { echo "$(date +%T) [v3] $*"; }
fail() { say "FAILED $1"; tail -qn 8 results/logs/v3_$1*.log | cut -c1-300; tar -czf out/f.part results/logs/v3_*.log && mv out/f.part out/v3_failed.tgz; exit 1; }
parts() { local n=$1 k=$2 p=() ok=1; shift 2; say "$n, $k at a time"; for ((j = 0; j < k; j++)); do python $X "$@" --part $j/$k > results/logs/v3_$n$j.log 2>&1 & p+=($!); done; for q in "${p[@]}"; do wait $q || ok=0; done; [[ $ok == 1 ]] || fail $n; }
G=$(( $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1) / 39000 )); [[ $G -ge 1 ]] || G=1; N="${NAMES:-validation cocodev0 cocodev1}"
python - $N <<'P'
import json, sys
I = json.load(open("output/witness/chain/items.json")); f = "output/witness/chain_placed/items.json"; json.dump({n: I[n] for n in sys.argv[1:]}, open(f, "w")); print({n: len(I[n]) for n in sys.argv[1:]})
P
parts places $((G * 2)) places; parts ask_both $G ask --arm both
for m in ${ARMS:-other photo place}; do parts ask_$m $G ask --arm $m --objects --names $(echo $N | tr ' ' '\n' | grep coco); done
python $X doubt > results/logs/v3_doubt.log 2>&1 || fail doubt; [[ -n ${QUIET:-} ]] || tail -n 1 results/logs/v3_doubt.log
tar -czf out/v.part $C/*.json results/logs/v3_*.log && mv out/v.part out/v3_look.tgz
python $X seed --part 0/$G > results/logs/v3_seed.log 2>&1 || fail seed
parts write $((G * 2)) write; parts believe $G believe; parts infill $G infill --names $N
tar -czf out/v.part $C/*.json output/witness/v2_placed/*.json results/logs/v3_*.log && mv out/v.part out/v3_chain.tgz; say DONE
