#!/usr/bin/env bash
# Counterfactual evidence margin (docs/RETELL_S4_PROTOKOL.md). Run after run_retell_s4.sh, in the same directory.
# Their matched controls are s4c_b0plus / s4cd_b0plus: same seed, batches and updates.
set -euo pipefail
cd "$(dirname "$0")/.."; mkdir -p results/logs
run() { local tag=$1; shift; echo "$(date +%T) start $tag"
  python scripts/06_train_retell.py --mode ours --attn lcr --no-epoch-eval --tag "$tag" "$@" > "results/logs/retell_$tag.log" 2>&1
  echo "$(date +%T) done $tag"; }
python scripts/06_train_retell.py --mode ours --attn lcr --tag cemsmoke --limit 32 --epochs 1 --cem 0.5 > results/logs/retell_cemsmoke.log 2>&1
grep -o "cem_gap_nats[^,}]*" results/logs/retell_cemsmoke.log
run cem          --cem 0.5
run cemd         --cem 0.5 --img-drop 0.5
run cem_notrust  --cem 0.5 --cem-no-trust
run cem_withdraw --cem 0.5 --cem-withdraw-only
tar -czf retell_cem_out.tgz results/retell_ours_cem*_lcr4.json results/logs/retell_cem*.log data/cache/pipeline/retell_ours_cem*_outputs.json
echo CEM DONE
