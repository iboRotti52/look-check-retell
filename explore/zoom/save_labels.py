"""AI judge (Claude, one judge, NOT human): labels written from the blind sheets before any zoomed score was computed. W wrong, U unclear, C correct."""
import json
from pathlib import Path
OUT = Path(__file__).parent / "out"
W = {4, 13, 17, 22, 27, 33, 34, 37, 40, 49, 52, 61, 67, 68, 69, 76, 83, 89, 107}
U = {7, 10, 24, 32, 35, 44, 46, 50, 55, 64, 65, 70, 72, 80, 82, 84, 87, 88, 94, 95, 96, 98, 103, 106}
new = json.load(open(OUT / "judge_key.json"))["judge"]
A = Path(__file__).parents[1] / "ceilings"
old = [dict(id=k["id"], cls=k["cls"], label=l["label"], source="audit") for k, l in zip(json.load(open(A / "audit_key.json")), json.load(open(A / "audit_labels.json"))) if k["part"] == "fit"]
lab = old + [dict(id=k["id"], cls=k["cls"], label="W" if n in W else "U" if n in U else "C", source="zoom") for n, k in enumerate(new)]
json.dump(lab, open(OUT / "ai_labels.json", "w"), indent=0)
from collections import Counter
print(Counter((l["source"], l["label"]) for l in lab)); print(Counter((k["stratum"], "W" if n in W else "U" if n in U else "C") for n, k in enumerate(new)))
