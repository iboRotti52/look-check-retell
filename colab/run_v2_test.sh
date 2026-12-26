#!/usr/bin/env bash
# Version two on the test pictures, on the machine where run_exam.sh witness finished (or with its exam_witness.tgz unpacked in the job folder). Frozen files only; no score is computed here.
set -uo pipefail
cd "$(dirname "$0")/.."; export PYTHONPATH=$PWD/scripts OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; mkdir -p results/logs out output/witness/v2; say() { echo "$(date +%T) [v2 test] $*"; }
python explore/v2/exam_v2.py check || exit 1; SYS=$(python -c "import json; print(json.load(open('results/v2_frozen.json'))['system'])"); AGAIN=; [[ $SYS == *infill+ ]] && AGAIN=again
G=$(( $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1) / 39000 )); [[ $G -ge 1 ]] || G=1
parts() { local n=$1 k=$2 p=() ok=1; shift 2; say "$n, $k at a time"; for ((j = 0; j < k; j++)); do "$@" --part $j/$k > results/logs/v2test_$n$j.log 2>&1 & p+=($!); done; for q in "${p[@]}"; do wait $q || ok=0; done; [[ $ok == 1 ]] || { say "FAILED $n"; tail -qn 6 results/logs/v2test_$n*.log | cut -c1-300; tar -czf out/f.part results/logs/v2test_*.log && mv out/f.part out/v2_failed.tgz; exit 1; }; }
if [[ $SYS == *:* ]]; then n=${SYS%%:*}; say "drafts of $n"; python explore/v2/teach.py draft --name $n --splits coco0 coco1 coco2 coco3 coco4 test > results/logs/v2test_draft.log 2>&1 || { say FAILED draft; exit 1; }
  python explore/v2/taught.py items --name $n; for q in doubt write believe infill $AGAIN; do k=$G; [[ $q == write ]] && k=$((G * 2)); parts $q $k python explore/v2/taught.py $q --name $n; done
else parts infill $G python explore/v2/infill.py --names coco0 coco1 coco2 coco3 coco4 test test-git; [[ -z $AGAIN ]] || parts again $G python explore/v2/infill.py --again --names coco0 coco1 coco2 coco3 coco4 test test-git; fi
tar -czf out/v2t.part results/logs/v2test_*.log $(ls output/witness/v2/infill_*.json output/witness/v2/again_*.json output/witness/v2/draft_*.json output/witness/chain_*/*.json output/witness/v2_*/*.json 2>/dev/null) && mv out/v2t.part out/v2_test.tgz; say DONE
