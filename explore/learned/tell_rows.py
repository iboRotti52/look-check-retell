"""The told name against the system without it: U, names, and the texts for the blind judge (protocol, "Doğru adı söyle"). CPU.

    python explore/learned/tell_rows.py fit | dev      # -> tell_rows_<split>.json, output/judge/tell_<split> by judge_distinct.py make tell_<split> explore/combined/out/tell_texts_<split>.json draft system top tell
"""
import sys

import numpy as np

import eye_law as L
import tell_system as T
from lcr import cache, chair, coco

STEMS = dict(fit=["cocofit0", "cocofit1", "cocofit2", "cocofit0-n1", "cocofit0-n2"], dev=["cocodev0", "cocodev1", "cocodev0-git", "cocodev1-git"])


def main(split):
    metric, ev, R, by, texts = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"), L.ev(), {}, {}, {}
    for s in STEMS[split]:
        if (T.Y.OUT / f"tell_{s}.json").exists():
            by.setdefault(s.partition("-")[2] or "beam", []).append(s)
    look = []
    for src, stems in by.items():
        raw, old, new, top = {}, {}, {}, {}
        for s in stems:
            raw |= {r["id"]: r["draft"] for r in cache.load_json(T.Y.P / f"A_{s}_lcr4.json")}; old |= T.Y.captions(s)["system"]; new |= T.captions(s); top |= T.captions(s, True); look += [(i, v) for i, v in cache.load_json(T.Y.OUT / f"tell_{s}.json").items() if len(v["kin"]) > 1]
        man = {i: coco.row(i) for i in raw}; m = {a: ev(c, raw, man, metric) for a, c in (("system", old), ("top", top), ("tell", new))}; u = {a: L.C.utility(x) for a, x in m.items()}; d = u["tell"] - u["system"]; b = np.random.default_rng(415).integers(0, len(d), (3000, len(d))); w = lambda t: L.C.words(t)
        for a, x in m.items():
            t = x.sum(0); R[f"{src}|{a}"] = dict(U=round(float(u[a].mean()), 2), removed=[int(t[7]), int(t[8])], added=[int(t[9]), int(t[10])], CHAIR_i=round(float(100 * t[2] / t[1]), 2), CIDEr=round(float(x[:, 0].mean()), 4)); print(src, a, R[f"{src}|{a}"])
        R[f"{src}|tell - system"] = [round(float(d.mean()), 3), *np.quantile(d[b].mean(1), [.025, .975]).round(3).tolist(), int((d > 0).sum()), int((d < 0).sum())]; print(src, "tell - system", R[f"{src}|tell - system"]); texts |= {f"{src}|{i}": dict(draft=w(raw[i]), system=w(old[i]), top=w(top[i]), tell=w(new[i])) for i in raw if w(new[i]) != w(old[i]) or w(top[i]) != w(old[i])}
    truth = lambda i: metric.ground_truth(coco.row(i)["objects"], coco.row(i)["captions"]); R["choice for Look"] = dict(n=len(look), look_right=sum(v["chosen"] in truth(i) for i, v in look), most_believed_right=sum(v["kin"][0] in truth(i) for i, v in look), differ=sum(v["chosen"] != v["kin"][0] for _, v in look)); print(R["choice for Look"])
    beam = {k: v for k, v in texts.items() if k.startswith("beam|") or split == "dev"}; rest = sorted(set(texts) - set(beam)); pick = [rest[k] for k in np.random.default_rng(415).permutation(len(rest))[:40]]; cache.save_json(beam | {k: texts[k] for k in pick}, L.OUT / f"tell_texts_{split}.json"); print(len(beam), "beam or dev,", len(rest), "others; judged", len(beam) + len(pick)); cache.save_json(R, L.HERE / f"tell_rows_{split}.json")


if __name__ == "__main__":
    coco.register(); main(sys.argv[1])
