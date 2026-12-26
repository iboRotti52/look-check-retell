#!/usr/bin/env bash
# The objects-only version, after run_v3.sh in the same folder (its answers are used again).   bash colab/run_v3_objects.sh NAME-OF-ARCHIVE
set -uo pipefail
cd "$(dirname "$0")/.."; export PYTHONPATH=$PWD/scripts OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; X=explore/v3/objects.py; say() { echo "$(date +%T) [objects] $*"; }
fail() { say "FAILED $1"; tail -qn 8 results/logs/v3obj_$1*.log | cut -c1-300; tar -czf out/f.part results/logs/v3obj_*.log && mv out/f.part out/objects_failed.tgz; exit 1; }
parts() { local n=$1 k=$2 p=() ok=1; say "$n, $k at a time"; for ((j = 0; j < k; j++)); do python $X $n --part $j/$k > results/logs/v3obj_$n$j.log 2>&1 & p+=($!); done; for q in "${p[@]}"; do wait $q || ok=0; done; [[ $ok == 1 ]] || fail $n; }
python explore/v3/freeze_objects.py check || exit 1
G=$(( $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1) / 39000 )); [[ $G -ge 1 ]] || G=1
python $X build --part 0/$G > results/logs/v3obj_build.log 2>&1 || fail build
parts write $((G * 2)); parts believe $G; parts infill $G
tar -czf out/o.part output/witness/chain_objects/*.json output/witness/v2_objects/*.json results/logs/v3obj_*.log && mv out/o.part out/$1.tgz; say DONE
