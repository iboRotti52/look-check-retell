#!/usr/bin/env bash
# Astra reads the sheets of tmp/read blind (it knows nothing of Look). -> tmp/read/labels.json
set -uo pipefail
cd "$(dirname "$0")"; O="$PWD/tmp/read"; S=$(mktemp -d); mkdir "$S/empty"; N=$(ls "$O/sheets" | wc -l | tr -d ' '); B=5; M=${1:?items}
for ((b = 0; b * B < N; b++)); do
  ( im=(); for ((k = b * B + 1; k <= (b + 1) * B && k <= N; k++)); do im+=(-i "$O/sheets/$(printf %02d $k).jpg"); done; a=$((b * B * 4 + 1)); z=$(( (b + 1) * B * 4 )); [[ $z -le $M ]] || z=$M
  { cat READ.md; echo "You see sheets with the images #$a to #$z. Read no file and run no command. Answer with the JSON object only: {\"$a\": \"T\", ...} with every number from $a to $z."; } | codex exec -m gpt-6.3-astra -c model_reasoning_effort="medium" -s read-only --skip-git-repo-check -C "$S/empty" -o "$S/a$b.json" "${im[@]}" - > "$S/log$b.txt" 2>&1 ) &
  (( (b + 1) % 4 )) || wait
done; wait
../../../.venv/bin/python - "$S" "$O" <<'P'
import glob, json, sys
O = {}
for f in glob.glob(sys.argv[1] + "/a*.json"):
    t = open(f).read(); O |= json.loads(t[t.index("{"):t.rindex("}") + 1])
import collections; print(len(O), collections.Counter(O.values())); json.dump(O, open(sys.argv[2] + "/labels.json", "w"))
P
