#!/usr/bin/env bash
# Builds the package of the final run (and of its rehearsal) from the working tree: code, small results, COCO splits. Weights travel as parts. Mac.
#   bash colab/pack_final.sh NAME       # -> output/colab_retell/NAME.tgz and parts/{exam,rival,things,people}.part-*; refuses if the package is not what was frozen
set -euo pipefail
cd "$(dirname "$0")/.."; N=${1:?name}; O=output/colab_retell; T=$(mktemp -d); mkdir -p "$T/job"; L="$T/list"
tar tzf $O/reh7b_job.tgz | sed 's#^job/##' | grep -v '/$' | grep . > "$L.old"
{ grep -vE '^A_B_lcr4.json.gz$' "$L.old"; find explore/learned explore/roots/eylem_sayi explore/combined explore/external explore/zoom explore/evidence explore/second_look explore/cem explore/flickr/check lcr scripts colab tests -maxdepth 2 \( -name '*.py' -o -name '*.sh' \); find explore/learned explore/combined explore/roots/eylem_sayi -maxdepth 1 -name '*.json' -size -400k; .venv/bin/python -c "import sys; sys.path[:0] = ['explore/learned']; import exam; print('\n'.join(f for f in exam.frozen_files() if not f.endswith('.pt') and not f.startswith('data/cache/owl/')))"; ls data/coco/kinds.json data/coco/lvis_answers.json.gz data/cache/learned/rival/names.json data/cache/learned/thing/names.json 2>/dev/null || true; } | sort -u > "$L"
while read -r f; do [[ -f $f ]] && echo "$f" || echo "gone: $f" >&2; done < "$L" > "$L.ok"
rsync -a --files-from="$L.ok" ./ "$T/job/"; tar xzf $O/reh7b_job.tgz -C "$T" job/A_B_lcr4.json.gz
rm -f "$T/job/results/retell_frozen.json" "$T"/job/results/lcr_final_*.json "$T"/job/results/lcr_ladder_test.json "$T"/job/results/lcr_law_*.json "$T"/job/results/lcr_eye_law_test.json
[[ -s results/retell_frozen.json ]] && cp results/retell_frozen.json "$T/job/results/" || true
.venv/bin/python - "$T/job" <<'P'
import hashlib, json, sys
from pathlib import Path
sys.path[:0] = ["explore/learned"]; import exam
J, F = Path(sys.argv[1]), Path("results/retell_frozen.json"); sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
here = {f: sha(Path(f)) for f in exam.frozen_files()}; then = json.loads(F.read_text())["sha256"] if F.exists() else here; big = {f for f in here if f.endswith(".pt") or f.startswith("data/cache/owl/")}      # these travel as parts or come from the release
bad = sorted(f for f in {*here, *then} if here.get(f) != then.get(f) or f not in big and sha(J / f) != then.get(f))
if bad:
    raise SystemExit("the test would be refused on the machine; changed, missing or not in the package: " + ", ".join(bad))
print(len(here), "files checked", "against the freeze" if F.exists() else "- NOT FROZEN: this package can only rehearse")
P
COPYFILE_DISABLE=1 tar --no-xattrs -czf "$O/$N.tgz" -C "$T" job; for w in rival things people; do f=data/cache/learned/own/$w.pt; [[ $w == rival ]] && f=data/cache/learned/rival/tagger.pt; [[ -s $f ]] && { rm -f $O/parts/$w.part-*; split -b 9000000 "$f" "$O/parts/$w.part-"; echo "$w $(shasum -a 256 "$f" | cut -c1-16)"; } || true; done
rm -f $O/parts/exam.part-*; split -b 9000000 "$O/$N.tgz" "$O/parts/exam.part-"; ls $O/parts/exam.part-*
ls -la "$O/$N.tgz" | awk '{print $5}'; shasum -a 256 "$O/$N.tgz" | cut -c1-12; rm -rf "$T"
