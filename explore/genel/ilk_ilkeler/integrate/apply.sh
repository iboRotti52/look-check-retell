#!/usr/bin/env bash
# Puts the choice rule into the system, ONLY after its Flickr8k gate has passed (protocol, "say karar turu geçti"). CPU, seconds. From the project folder: bash explore/genel/ilk_ilkeler/integrate/apply.sh
set -euo pipefail
D=explore/genel/ilk_ilkeler/integrate; L=explore/learned; cmp -s "$L/lcr_rows.py" "$D/lcr_rows_before.py" || { echo "lcr_rows.py has changed since this was prepared: merge by hand" >&2; exit 1; }
cp $D/choice.py $D/choice_idf.json $D/test_choice.py $D/lcr_rows.py $D/test_lcr_rows.py $L/
.venv/bin/python - <<'P'
p = "explore/learned/exam.py"; s = open(p).read(); a = '"lcr_rows", '; assert s.count(a) == 1; s = s.replace(a, '"lcr_rows", "choice", ')
if "choice_idf.json" not in s:
    i = s.index("FILES = ["); s = s[:i + 9] + '"explore/learned/choice_idf.json", ' + s[i + 9:]
open(p, "w").write(s)
P
LCR_DEVICE=cpu .venv/bin/python -m pytest -q $L/test_choice.py $L/test_lcr_rows.py $L/test_once.py $L/test_exam.py
