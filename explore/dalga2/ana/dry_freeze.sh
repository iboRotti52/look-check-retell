#!/usr/bin/env bash
# Rehearses freeze and packaging in a copy that can only write inside itself (25 Dec: an earlier copy with a linked lcr/ froze the real project for 14 seconds). CPU, a minute.   bash explore/dalga2/ana/dry_freeze.sh
set -euo pipefail
PR=$(cd "$(dirname "$0")/../../.."; pwd); [[ ! -e "$PR/results/retell_frozen.json" ]] || { echo "the project is frozen: nothing to rehearse" >&2; exit 1; }
T=$(cd "$(mktemp -d)"; pwd -P)/p; mkdir -p "$T/output/colab_retell/parts"; cd "$PR"; rsync -a --exclude=out --exclude=tmp --exclude=__pycache__ --exclude='*.tgz' explore lcr scripts tests results colab "$T/"; mkdir -p "$T/explore/combined/out"; ln -s "$PR/data" "$T/data"; ln -s "$PR/.venv" "$T/.venv"; cp ./*.txt "$T/"; cp output/colab_retell/reh7b_job.tgz "$T/output/colab_retell/"; cd "$T"; export LCR_DEVICE=cpu
.venv/bin/python - <<'P'
import os, sys; sys.path[:0] = ["explore/learned"]
import exam
from lcr import config
here = os.path.realpath("."); assert str(config.RESULTS).startswith(here) and str(exam.ROOT).startswith(here), ("would write outside the copy", config.RESULTS, exam.ROOT); print("writes inside the copy only")
P
.venv/bin/python explore/learned/exam.py freeze 2>&1 | grep -v Redirect | tail -1
.venv/bin/python -c "
import json; q = json.load(open('results/retell_frozen.json')); print([w for w in ('person_word', 'rider_word', 'one_repair', 'once.py', 'exam_judge', 'own_data', 'things.pt', 'people.pt') if not any(w in k for k in q['sha256'])] or 'nothing missing', len(q['sha256']), 'rider' in q['recipe'])"
bash colab/pack_final.sh exam_job 2>&1 | grep -v "^gone" | tail -7; tar tzf output/colab_retell/exam_job.tgz | grep -E "retell_frozen.json|rider_word.py|/JUDGE.md"; [[ ! -e "$PR/results/retell_frozen.json" ]] && echo "the project itself is not frozen"
