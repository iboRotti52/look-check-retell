"""Does the rehearsal on the machine agree with what was judged on this Mac? CPU.   python check_rehearsal.py FOLDER (the unpacked archives)"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; D = Path(sys.argv[1]); load = lambda p: json.loads(Path(p).read_text()); sys.path[:0] = [str(ROOT / d) for d in ("explore/learned", "explore/combined", "")]
from eye_system import C  # noqa: E402

n, P = C.words, D / "data/cache/pipeline"
for f in ("lcr_exam_rehearsal", "lcr_exam_flickr_validation", "lcr_exam_flickr_validation-git"):
    r = D / f"results/{f}.json"
    if not r.exists():
        print("missing", r); continue
    q = load(r); print(f, q["counts"]); [print("  ", k.upper(), v) for k, v in q.items() if k in ("primary", "secondary")]
    for a, x in q["systems"].items():
        print("  ", a.ljust(16), {k: x[k] for k in ("U", "CHAIR_i", "CIDEr", "changed", "LCR_U_minus_this") if k in x})
for s, f in (("coco", "lcr_exam_rehearsal"), ("validation", "lcr_exam_flickr_validation"), ("validation-git", "lcr_exam_flickr_validation-git")):
    if not (P / f"{f}_captions.json").exists():
        continue
    S = load(P / f"{f}_captions.json"); B = S["B0"]
    if s == "coco":
        T = load(ROOT / "explore/dalga2/bastan/tmp/texts.json"); q = [(k.split("|")[1], v["LCR"] if ":action" in k else v["one_look"], "one repair") for k, v in T.items() if k.startswith("beam")] + [(k.split("|")[1], v["LCR"], "person") for k, v in load(HERE / "person_texts.json").items() if k.startswith("cocodev") and "-git" not in k]
    else:
        w = "GIT" if "git" in s else "beam"; q = [(k.split("|")[1], v["one_look"], "one repair") for k, v in load(ROOT / "output/reh_exam/explore/combined/out/one_texts_flickr.json").items() if k.startswith(w) and ":action" not in k] + [(k.split("|")[1], v["LCR"], "person") for k, v in load(HERE / "person_texts_flickr.json").items() if k.startswith(f"{s}|")]
    for kind in ("one repair", "person"):
        x = [(i, t) for i, t, k in q if k == kind]; same = sum(n(S["LCR"][i]) == n(t) for i, t in x); print(s, kind, ": judged captions reproduced", same, "of", len(x)); [print("     ", S["LCR"][i], "|", t) for i, t in x if n(S["LCR"][i]) != n(t)][:4]
