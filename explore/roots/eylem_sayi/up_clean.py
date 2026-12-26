"""The "only upward" sample without pictures that I had already seen in the exam or the first sample, one caption per picture. -> up_clean.json"""
from collections import Counter
from pathlib import Path

import json
H = Path(__file__).resolve().parent; J = lambda n: json.loads((H / n).read_text()); E, L = J("number_judge_up_key.json"), J("number_judged_up.json"); exam = {e["image"] for e in J("exam.json")["items"]}; G, seen = {}, set()
for n, t in enumerate(E):
    v = L[str(n + 1)]; w = "tie" if v == "=" else "new" if (v == "A") == bool(t["flip"]) else "old"; ks = [f"all {t['stated'][0]}"]
    if t["image"] not in exam | seen:
        ks += [f"unseen {t['stated'][0]}", f"unseen {t['stated'][0]} {t['source']}"]
    seen.add(t["image"])
    for k in ks:
        G.setdefault(k, Counter())[w] += 1
print(G); (H / "up_clean.json").write_text(json.dumps(G))
