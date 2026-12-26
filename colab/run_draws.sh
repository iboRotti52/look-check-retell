#!/usr/bin/env bash
# The captioner's own other captions of the doubtful images, then their claims' features (picked up by train.py). Runs beside run_learned.sh.
set -uo pipefail
cd "$(dirname "$0")/.."; export PYTHONPATH=$PWD/scripts; say() { echo "$(date +%T) [draws] $*"; }
[[ -s out/draws.tgz ]] || python explore/learned/draws.py --split cocofit0 cocofit1 cocofit2 cocodev0 cocodev1 > results/logs/draws.log 2>&1 || { say FAILED draws; tail -n 12 results/logs/draws.log; exit 1; }
say sampled; tar -czf out/draws.part data/cache/learned/draws_*.json && mv out/draws.part out/draws.tgz
one() { python explore/learned/claim_features.py --split $1 --candidates draws_ > results/logs/draws_feat_$1.log 2>&1 || { echo "FAILED $1"; tail -n 12 results/logs/draws_feat_$1.log; }; }; export -f one
printf '%s\n' cocofit0 cocofit1 cocofit2 cocodev0 cocodev1 | xargs -P 2 -I{} bash -c 'one {}'; say features DONE
python - <<'P'
import glob, numpy as np
np.savez_compressed("out/draws_scalars.npz", **{f"{f.split('cand_draws_')[1][:-4]}|{k}": np.load(f)[k] for f in glob.glob("data/cache/learned/cand_draws_*.npz") for k in ("key", "scalars", "right")})
P
cp out/draws_scalars.npz /tmp/x.npz; tar -czf out/draws_scalars.part -C out draws_scalars.npz && mv out/draws_scalars.part out/draws_scalars.tgz; rm -f out/draws_scalars.npz
