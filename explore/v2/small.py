"""Version two, part 2: does a smaller witness, or one of another family, see the same errors? The question and the threshold of the chain, unchanged.
    python explore/v2/small.py ask MODEL ...      GPU -> output/witness/v2/small_<name>.json
    python explore/v2/small.py read               CPU -> explore/v2/small.json"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(ROOT / d) for d in ("explore/learned", "explore/combined", "explore/dalga2/ana", "explore/dalga2/literatur", "")]
import witness_system as S  # noqa: E402

OUT = ROOT / "output/witness/v2"; MODELS = {"Qwen/Qwen3-VL-2B-Instruct": "89644892e4d85e24eaac8bacfd4f463576704203", "Qwen/Qwen3-VL-4B-Instruct": "ebb281ec70b05090aa6165b016eac8ec08e71b17", "OpenGVLab/InternVL3_5-8B-HF": "741a7d03020411e666c6109218ab71e08151ef86", "llava-hf/llava-onevision-qwen2-7b-ov-hf": "0d50680527681998e456c7b78950205bedd8a068"}


def items():
    P = [(p["image"], p["text"].strip().rstrip(".")) for p in json.loads((ROOT / "output/witness/people/pieces.json").read_text()) if p["image"].startswith("cocodev")]; F = [(d["id"], d["text"]) for d in json.loads((ROOT / "output/witness/items.json").read_text()) if d["set"] in ("validation", "coco")]; return sorted({(f"{i}|{t}", i, t) for i, t in P + F})


def ask(*names):
    import torch
    OUT.mkdir(parents=True, exist_ok=True)
    for n in names or MODELS:
        S.MODEL, S.REVISION = n, MODELS[n]; W, pic = S.Witness(), S.pictures(); S.loop(items(), OUT / f"small_{n.split('/')[1]}.json", lambda B: dict(zip([b[0] for b in B], W.wrong([b[2] for b in B], [pic(b[1]) for b in B]))), 32); del W; torch.cuda.empty_cache()


def read():
    import human as H
    import witness as W
    from lcr import cache
    P = [p for p in json.loads((ROOT / "output/witness/people/pieces.json").read_text()) if p["image"].startswith("cocodev")]; F = {}
    for r in W.ROUNDS[:2]:
        K, L = json.loads((ROOT / f"output/judge/{r}/key.json").read_text())["items"], json.loads((ROOT / f"output/judge/{r}_view/labels.json").read_text())
        for m, k in enumerate(K):
            for x, t in k["printed"].items():
                F.setdefault(f"{k['id']}|{t}", dict(image=k["id"], bad=sum(L[str(m + 1)][x].values()) > 0))
    big = {k: v for f in (ROOT / "output/witness/people").glob("wrong_*.json") for k, v in json.loads(f.read_text()).items()}; own = {f"{k.split('|')[1]}|{v['text']}": v["wrong"] for k, v in json.loads((ROOT / "output/witness/answers.json").read_text()).items() if k.startswith("validation|")}; A = {"Qwen3-VL-8B-Instruct (used)": big | own}
    for f in sorted(OUT.glob("small_*.json")):
        A[f.stem[6:]] = json.loads(f.read_text())
    R = {}
    for n, a in A.items():
        g = lambda p: a.get(f"{p['image']}|{p['text']}", a.get(f"{p['image']}|{p['text'].strip().rstrip('.')}")); X = {"people's marks": [p | dict(w=g(p)) for p in P], "Flickr8k, AI judge": [v | dict(w=a[k]) for k, v in F.items() if k in a]}
        R[n] = {s: H.read(q, "w") | dict(doubted=round(sum(p["w"] > 0 for p in q) / len(q), 3), caught=round(sum(p["w"] > 0 and p["bad"] for p in q) / sum(p["bad"] for p in q), 3)) for s, q in X.items()}; print(n, *(f"\n   {s} {v}" for s, v in R[n].items()))
    cache.save_json(R, HERE / "small.json")


if __name__ == "__main__":
    ask(*sys.argv[2:]) if sys.argv[1] == "ask" else read()
