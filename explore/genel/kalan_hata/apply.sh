#!/usr/bin/env bash
# Puts "say it once" into the system (CPU only, no model runs again). From the project folder: bash explore/genel/kalan_hata/apply.sh
set -euo pipefail
H=explore/genel/kalan_hata; L=explore/learned
sed 's/parents\[3\]/parents[2]/' $H/once.py > $L/once.py; cp $H/test_once.py $L/test_once.py; patch -p1 < $H/lcr_rows.patch
"${PY:-.venv/bin/python}" -m pytest -q $L/test_once.py $L/test_lcr_rows.py $L/test_exam.py
