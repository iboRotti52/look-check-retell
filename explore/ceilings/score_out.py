"""CPU: score explore/ceilings/out/B_cal_*.json with the same proxy columns as ceilings.py."""
from ceilings import *
score({i: row[i]["draft"] for i in cal}, "draft"); score(J("retell_eval_B_cal_LCR-A.json")["captions"], "LCR-A")
for f in sorted((H / "out").glob("B_cal_*.json")):
    if "_DRY" not in f.name: score(json.load(open(f))["captions"], f.stem)
gate = lambda f: s4(f) and dis(f) and f["kind"] != "stuff"
score(system(gate, "today"), "rule edit, LCR-A gate, stuff exempt"); score(system(lambda f: gate(f) and f["act"] == "remove", "today"), "  same, remove only")
