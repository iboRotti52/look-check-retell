"""Captions of the captioner variants on the 340 images: CIDEr, BLEU-4, broken words, CHAIR. CPU. -> variants.json
    python explore/roots/altyazici/score.py"""
from forget import *


def main():
    import eye_law as L
    import spelling
    from lcr import metrics
    first, bad = images(); words = spelling.lexicon(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); ev = L.ev(); D = drafts(); R = {}
    arms = {"stored B0": D} | {p.stem[9:]: cache.load_json(p) for p in sorted(HERE.glob("captions_*.json"))}
    arms |= {n + " first sentence": {i: t.split(".")[0].strip() for i, t in C.items()} for n, C in arms.items() if n.startswith("1")}
    for part, ids in (("random", first), ("broken", bad)):
        for n, C in arms.items():
            if not all(i in C for i in ids):
                print(n, "incomplete"); continue
            c = {i: L.C.words(C[i]) for i in ids}; s = metrics.caption_scores(c, {i: coco.row(i)["captions"] for i in ids}); m = ev(c, {i: L.C.words(D[i]) for i in ids}, {i: coco.row(i) for i in ids}, metric).sum(0)
            R[f"{part} {n}"] = dict(CIDEr=s["CIDEr"], BLEU4=s["BLEU-4"], broken=sum(spelling.broken(t, words) is not None for t in c.values()), CHAIR_i=float(100 * m[2] / m[1]), recall=float(100 * m[5] / m[4]), length=float(np.mean([len(t.split()) for t in c.values()])), n=len(ids)); print(part, n, {k: round(v, 3) for k, v in R[f"{part} {n}"].items()})
    cache.save_json(R, HERE / "variants.json")


if __name__ == "__main__":
    coco.register(); main()
