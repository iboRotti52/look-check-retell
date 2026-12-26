#!/usr/bin/env bash
# One large GPU, everything at once: 100 draws per cocofit image (more_samples.py) and the Flickr8k branch rehearsal.
set -uo pipefail
cd "$(dirname "$0")/.."; mkdir -p results/logs out; export PYTHONPATH=$PWD/scripts; say() { echo "$(date +%T) [g4] $*"; }
say setup; SETUP_ONLY=1 bash colab/run_retell_s4.sh > results/logs/g4_setup.log 2>&1 || { say FAILED setup; tail -n 20 results/logs/g4_setup.log; exit 1; }
head -n 3 results/logs/g4_setup.log
(bash colab/run_rehearsal_flickr.sh) & f=$!
{ python scripts/55_coco_chair.py prepare --split fit && python scripts/55_coco_chair.py features --split fit --what blip; } > results/logs/samples_setup.log 2>&1 || { say FAILED images; tail -n 20 results/logs/samples_setup.log; }
say draws; for k in 0 1 2; do python scripts/32_check_consistency.py --stem A_cocofit${k}_lcr4 --samples 100 --tag 100 --bs ${BS:-4} > results/logs/samples_$k.log 2>&1 & p[$k]=$!; done
ok=1; for k in 0 1 2; do wait ${p[$k]} || { ok=0; say "FAILED draws $k"; tail -n 15 results/logs/samples_$k.log; }; done
[[ $ok == 1 ]] && tar -czf out/external.part data/cache/pipeline/A_cocofit*_lcr4_cons100.json results/logs/samples_*.log && mv out/external.part out/external.tgz && say "draws done"
wait $f; say ALL DONE
