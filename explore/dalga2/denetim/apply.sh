#!/usr/bin/env bash
# Puts the repairs of the final run into the project (before the freeze). CPU, a minute. From the project folder: bash explore/dalga2/denetim/apply.sh
# If the choice rule passes its Flickr8k judge: this first, then explore/genel/ilk_ilkeler/integrate/apply.sh, then .venv/bin/python explore/dalga2/denetim/after_choice.py
set -euo pipefail
D=explore/dalga2/denetim; [[ ! -e results/retell_frozen.json ]] || { echo "already frozen: nothing may change" >&2; exit 1; }
git apply --check "$D/saturday.patch" || { echo "a file has changed since this was prepared: merge by hand" >&2; exit 1; }
git apply "$D/saturday.patch"
LCR_DEVICE=cpu .venv/bin/python -m pytest -q explore/learned/test_{exam,exam_judge,once,lcr_rows}.py
