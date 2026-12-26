"""My reading of every surviving error (all_random) and every spoiled caption (final_*), picture and stored record side by side -> causes.json. One reader (Claude), one main cause each."""
from collections import Counter
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
SURVIVE = {"never asked: number": [10, 14, 134, 143, 155, 166, 180, 186], "never asked: thing outside the 80": [4, 29, 69, 93, 98, 112, 120, 138, 139], "never asked: verb without a question (put, cover, parasail, pitch)": [40, 79, 91, 142], "never asked: language (repetition, a/an)": [18, 28, 189], "never asked: attribute, relation": [30, 114],
           "asked and believed": [21, 38, 42, 187], "doubted, no believed rival, so no repair": [99], "our repair was wrong": [163], "judge wrong or arguable": [92, 94, 125, 129, 157, 192]}
SPOILED = {"true verb doubted: the rival is another true description": ["b28", "b39", "b99", "b123", "b138", "b180", "g5", "f17", "f201", "f23", "f35", "f47", "f56", "f58", "f81", "f133", "f150", "f165", "f167"],
           "true verb doubted: the rival belongs to somebody else in the picture": ["b66", "b159", "b171", "g108", "f146"], "fair doubt, the rest of the new sentence is wrong or poorer (verb)": ["b27", "g83", "f6", "f116", "f136", "f138"],
           "true object doubted: the word means something else (street light, pitcher, trolley, cable car)": ["b34", "b57", "g77", "f164"], "fair doubt, the new sentence is wrong or poorer (object)": ["b167", "g49", "g57", "g81", "g96", "g104"],
           "word step: a real word called none (triathlon)": ["f49"], "word step: the new sentence is poorer": ["b103", "b115", "b170", "f189"], "judge arguable": ["f11", "f32"]}
S, P = sum(SURVIVE.values(), []), sum(SPOILED.values(), []); assert len(S) == len(set(S)) == 38 and len(P) == len(set(P)) == 47
R = dict(survive={k: dict(n=len(v), items=v) for k, v in SURVIVE.items()}, spoiled={k: dict(n=len(v), items=v) for k, v in SPOILED.items()}); json.dump(R, open(HERE / "causes.json", "w"), indent=1)
for g, q in R.items():
    print(g); [print("  ", v["n"], k) for k, v in q.items()]
