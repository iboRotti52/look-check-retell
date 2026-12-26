#!/usr/bin/env bash
# Texts of the claims that the seeing Check doubts, in N parallel parts, in /content/job: bash colab/run_seeing.sh fit | dev [N]. Resumes from seeing_edits_<split>.json.
set -u
cd "$(dirname "$0")/.."; export PYTHONPATH=$PWD/scripts OMP_NUM_THREADS=2; S=$1; N=${2:-5}; O=explore/combined/out; mkdir -p $O results/logs out
python - $S $N <<'P'
import json, os, sys
O, s, n = "explore/combined/out/", sys.argv[1], int(sys.argv[2]); J = json.load(open(O + f"seeing_jobs_{s}.json")); f = O + f"seeing_edits_{s}.json"; old = json.load(open(f)) if os.path.exists(f) else dict(texts={}, pool={})
J = [q for q in J if q["id"] not in old["pool"] or not (q["have"] or q["key"] in old["texts"])]; part = {i: k % n for k, i in enumerate(sorted({q["id"] for q in J}))}; print(len(J), "claims to write")
for k in range(n):
    json.dump([q for q in J if part[q["id"]] == k], open(O + f"seeing_jobs_{s}p{k}.json", "w")); os.path.exists(O + f"seeing_edits_{s}p{k}.json") and os.remove(O + f"seeing_edits_{s}p{k}.json")
P
for k in $(seq 0 $((N - 1))); do python explore/learned/seeing_edits.py write ${S}p$k > results/logs/seeing_${S}p$k.log 2>&1 || { echo "FAILED seeing $S $k"; tail -n 8 results/logs/seeing_${S}p$k.log; } & done; wait
python - $S $N <<'P' || { echo "FAILED seeing $S: parts are missing"; exit 1; }
import json, os, sys
O, s, n = "explore/combined/out/", sys.argv[1], int(sys.argv[2]); f = O + f"seeing_edits_{s}.json"; R = json.load(open(f)) if os.path.exists(f) else dict(texts={}, pool={})
for k in range(n):
    d = json.load(open(O + f"seeing_edits_{s}p{k}.json")); [R[a].update(d[a]) for a in R]
J = json.load(open(O + f"seeing_jobs_{s}.json")); assert all(q["id"] in R["pool"] and (q["have"] or q["key"] in R["texts"]) for q in J); json.dump(R, open(f, "w"))
P
tar -czf out/seeing.part $O/seeing_edits_$S.json results/logs/seeing_$S*.log && mv out/seeing.part out/seeing_$S.tgz; echo "$(date +%T) [seeing $S] DONE"
