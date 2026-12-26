#!/usr/bin/env bash
# Blind judging by GPT-6.3 Astra: sheets of output/judge/TAG -> labels.json. It sees only the attached pictures and the instructions. Every finished call is kept in TAG/calls_B, so after a usage limit the same command goes on where it stopped.
#   bash explore/learned/astra_judge.sh TAG [sheets per call] [instructions]
set -uo pipefail
cd "$(dirname "$0")/../.."; T=${1:?tag}; B=${2:-5}; G=${3:-explore/learned/JUDGE.md}; O="$PWD/output/judge/$T"; S="$O/calls_$B"
[[ ! -e output/ASTRA_PAUSED ]] || grep -qxF "$T" output/ASTRA_PAUSED || { echo "Astra is paused by the user except for the rounds in output/ASTRA_PAUSED: nothing done" >&2; exit 4; }
[[ -s "$O/key.json" ]] || { echo "no sheets: $O" >&2; exit 3; }
[[ -s "$O/labels.json" && ! -d "$S" ]] && { echo "$O/labels.json is there, but not from this script with $B sheets per call: nothing done" >&2; exit 3; }
mkdir -p "$S"; K=$(cat "$O/key.json" "$G" | shasum -a 256 | cut -c1-16); [[ -s "$S/key" ]] || echo "$K" > "$S/key"; [[ $(cat "$S/key") == "$K" ]] || { echo "the sheets or the instructions changed since the answers in $S were given: nothing done" >&2; exit 3; }
E=$(mktemp -d); N=$(ls "$O/sheets" | wc -l | tr -d ' '); M=$(.venv/bin/python -c "import json;print(len(json.load(open('$O/key.json'))['items']))")
for ((b = 0; b * B < N; b++)); do
  [[ -s "$S/a$b.json" ]] && continue
  ( im=(); for ((k = b * B + 1; k <= (b + 1) * B && k <= N; k++)); do im+=(-i "$O/sheets/$(printf %02d $k).jpg"); done; a=$((b * B * 4 + 1)); z=$(( (b + 1) * B * 4 )); [[ $z -le $M ]] || z=$M
    { cat "$G"; if [[ $G == *FAULTS.md ]]; then echo "
You see sheets with the images #$a to #$z. The captions come from different systems; read no file and run no command, use only the attached pictures.
Answer with the JSON object only: {\"$a\": {\"A\": {\"object\": 0, \"action\": 0, \"count\": 0, \"attribute\": 0, \"broken\": 0}, ...}, ...} with every number from $a to $z and exactly the letters printed for it."; else echo "
You see sheets with the images #$a to #$z. The captions come from different systems; you must not learn which is which, so read no file and run no command: judge only from the attached pictures. A clearly wrong action is a clear error; if a still picture cannot settle it (standing or slowly walking), do not punish it. A readable misspelling is not broken but costs a point; a non-word that spoils the sentence or a loop of repeated words is broken. Use the whole 1-5 scale.
Answer with the JSON object only, no other text: {\"$a\": {\"A\": {\"absent\": 0, \"broken\": 0, \"score\": 5}, ...}, ...} with every number from $a to $z and exactly the letters printed for it."; fi; } | codex exec -m gpt-6.3-astra -c model_reasoning_effort="medium" -s read-only --skip-git-repo-check -C "$E" -o "$S/a$b.json" "${im[@]}" - > "$S/log$b.txt" 2>&1 ) &
  (( (b + 1) % 5 )) || wait
done; wait
# an answer that does not hold exactly the printed letters with every number is set aside, so the same command asks again only for it
.venv/bin/python - "$S" "$O" $((B * 4)) "$G" <<'P'
import glob, json, os, re, sys
K, B = json.load(open(sys.argv[2] + "/key.json"))["items"], int(sys.argv[3]); NEED = {"object", "action", "count", "attribute", "broken"} if sys.argv[4].endswith("FAULTS.md") else {"absent", "broken", "score"}
for f in glob.glob(sys.argv[1] + "/a*.json"):
    b = int(re.search(r"a(\d+)\.json$", f)[1]); want = {str(n + 1): set(K[n]["printed"]) for n in range(b * B, min((b + 1) * B, len(K)))}
    try:
        t = open(f).read(); q = json.loads(t[t.index("{"):t.rindex("}") + 1]); ok = {n: set(v) for n, v in q.items()} == want and all(isinstance(x.get(k), (int, float)) for v in q.values() for x in v.values() for k in NEED)
    except (ValueError, TypeError, AttributeError):
        ok = False
    if not ok:
        os.replace(f, f + ".bad"); print("unusable answer set aside:", f + ".bad")
P
rm -f "$O/labels.json"; L=$(for ((b = 0; b * B < N; b++)); do [[ -s "$S/a$b.json" ]] || cat "$S/log$b.txt" 2>/dev/null; done | grep -m1 -o "hit your usage limit.*"); [[ -z $L ]] || { echo "STOPPED, no labels written: $L"; exit 2; }
.venv/bin/python - "$S" "$O" <<'P'
import glob, json, sys
O = {}
for f in glob.glob(sys.argv[1] + "/a*.json"):
    t = open(f).read(); O |= json.loads(t[t.index("{"):t.rindex("}") + 1])
K = json.load(open(sys.argv[2] + "/key.json"))["items"]; bad = [n + 1 for n, k in enumerate(K) if set(O.get(str(n + 1), {})) != set(k["printed"])]; print(len(O), "of", len(K), "judged; missing:", bad, "-> run the same command again" if bad else "")
if not bad:
    json.dump(O, open(sys.argv[2] + "/labels.json", "w"))
P
for ((b = 0; b * B < N; b++)); do [[ -s "$S/a$b.json" ]] || { echo "call $b gave nothing usable:"; tail -n 2 "$S/log$b.txt"; break; }; done
grep -lE "^exec " "$S"/log*.txt | wc -l | sed 's/$/ calls ran a command/'
[[ -s "$O/labels.json" ]]
