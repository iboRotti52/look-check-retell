"""Does the ready-made witness see what PEOPLE marked as wrong? M-HalDetect pieces on pictures shared with cocofit / cocodev (explore/dalga2/literatur/human.py). The witness's question is the one of the chain, unchanged.
    python witness_people.py ask  [k/n]   GPU -> output/witness/people/wrong*.json
    python witness_people.py read         CPU -> witness_people.json"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / d) for d in ("explore/learned", "explore/dalga2/literatur", "")]
import witness_system as S  # noqa: E402

OUT = ROOT / "output/witness/people"; pieces = lambda: json.loads((OUT / "pieces.json").read_text())


def ask(part="0/1"):
    W, pic = S.Witness(), S.pictures(); D = sorted({(f"{p['image']}|{p['text']}", p["image"], p["text"]) for p in pieces()}); k, n = map(int, part.split("/")); S.loop(D[k::n], OUT / f"wrong_{k}.json", lambda B: dict(zip([b[0] for b in B], W.wrong([b[2].strip().rstrip(".") for b in B], [pic(b[1]) for b in B]))), 48)


def read():
    import human as H
    from lcr import cache
    A = {k: v for f in OUT.glob("wrong_*.json") for k, v in json.loads(f.read_text()).items()}; P = [p | dict(w=A[f"{p['image']}|{p['text']}"]) for p in pieces()]; R = {}
    for part in ("cocofit", "cocodev"):
        q = [p for p in P if p["image"].startswith(part)]
        for name, z in dict(all=q, object=[p for p in q if p["objects"]], no_absent=[p for p in q if not p["absent"]]).items():
            R[f"{part}/{name}"] = r = H.read(z, "w"); d = [p for p in z if p["w"] > 0]; r.update(doubted=len(d), precision=round(sum(p["bad"] for p in d) / max(len(d), 1), 3), caught=round(sum(p["bad"] for p in d) / max(sum(p["bad"] for p in z), 1), 3)); print(part, name, r)
    cache.save_json(R, HERE / "witness_people.json")


if __name__ == "__main__":
    ask(*sys.argv[2:]) if sys.argv[1] == "ask" else read()
