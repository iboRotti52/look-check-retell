#!/usr/bin/env bash
# In /content/job (needs decoder_A.pt, data/cache/blip/{train,validation}.f16.npy, karpathy_fit.json). Resumes.
set -uo pipefail
cd "$(dirname "$0")/../../.."; export PYTHONPATH=$PWD/scripts; mkdir -p out results/logs; R=explore/roots/altyazici/refit.py; S="cocofit0 cocofit1 cocofit2"
python $R draft --arm rare $S > results/logs/refit_rare.log 2>&1 && python $R train > results/logs/refit_train.log 2>&1 && python $R draft --arm refit $S > results/logs/refit_draft.log 2>&1 || { tail -n 12 results/logs/refit_*.log; exit 1; }
tar -czf out/refit.part explore/roots/altyazici/captions_{rare,refit}_cocofit?.json explore/roots/altyazici/refit_log.json data/cache/ckpt/decoder_A_in.pt results/logs/refit_*.log && mv out/refit.part out/refit.tgz; echo DONE
