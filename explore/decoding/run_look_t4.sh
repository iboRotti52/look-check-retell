#!/usr/bin/env bash
# Route 3 on one T4, in the job directory, after run_coco.sh SPLIT=dev PREP_ONLY=1 and the dev samples of run_dev_compare.sh.
# cocofit stages are skipped file by file when route 2 has already made them (same names).
set -euo pipefail
cd "$(dirname "$0")/../.."; mkdir -p results/logs; D=explore/decoding; L=results/logs/look
say() { echo "$(date +%T) $*"; }
for s in cocodev0 cocodev1; do for x in "" _capsig _cons; do
  [[ -s data/cache/pipeline/A_${s}_lcr4$x.json ]] || { echo "missing A_${s}_lcr4$x.json" >&2; exit 1; }; done; done
python $D/look_prepare.py manifest
say images;    python $D/look_prepare.py stage prepare  > ${L}_prepare.log 2>&1
say features;  python $D/look_prepare.py stage features > ${L}_features.log 2>&1
say records;   python $D/look_prepare.py stage records  > ${L}_records.log 2>&1
say signals;   python $D/look_prepare.py stage signals  > ${L}_signals.log 2>&1
for s in cocofit0 cocofit1 cocofit2; do say "samples $s"
  python scripts/32_check_consistency.py --stem A_${s}_lcr4 --bs 32 > ${L}_cons_$s.log 2>&1; done
say "smoke"; python $D/look_probe.py --split cocodev0 --limit 20
say "probes"; python $D/look_probe.py --split cocofit0 cocofit1 cocofit2 cocodev0 cocodev1 2>&1 | tee ${L}_probe.log
say "analysis"; python $D/look_analyse.py | tee ${L}_analyse.log
if [[ -s $D/out/look_models.json ]]; then say "captions"; python $D/look_run.py; fi
tar -czf look_out.tgz $D/out ${L}_*.log $(ls data/cache/pipeline/A_cocofit*.json data/cache/pipeline/coco_eval_cocodev?_S-look*.json 2>/dev/null)
say LOOK DONE
