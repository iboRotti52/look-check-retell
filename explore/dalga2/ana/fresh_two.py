"""The number rule ("two" -> three/several, explore/learned/number_word.py, unchanged) on Flickr8k training pictures that neither the word eye nor the rule has seen (protocol, "sayı kuralı yeni fotoğraflarda bir kez daha").
    python fresh_two.py run      Mac GPU, resumes: the word eye on our half-B drafts that state "two"; GIT's drafts of both halves; the eye on those that state "two"
    python fresh_two.py sheets | read"""
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / d) for d in ("explore/external", "explore/roots/eylem_sayi", "explore/learned", "explore/combined", "")]
from lcr import cache, chair, coco, config, data  # noqa: E402

OUT = ROOT / "output/fresh_two"; OUT.mkdir(exist_ok=True); coco.register(); M = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); norm = lambda t: " ".join(re.findall(r"[a-z]+", t.lower()))


def states_two(t):
    import words as W
    return any(p.split()[0] == "two" and n == 2 and not o and " + " not in p for n, o, p in W.counts(norm(t), M).values())


def ours():
    return {r["id"]: norm(r["draft"]) for r in cache.load_json(config.CACHE / "pipeline/A_B_lcr4.json")}


def eye(ids, name):
    dst = OUT / f"eye_{name}.npz"
    if dst.exists():
        return
    import rivaleye
    import tagger as T
    import torch
    rivaleye.install(); dev = config.device(); model, cls = T.load(dev); x = T.predict(model, torch.utils.data.DataLoader(T.Images(ids, data.load_image, model.vision.config.image_size), 8, num_workers=0), dev, mirror=True); np.savez_compressed(dst, ids=np.array(ids), names=np.array(cls), logits=x.astype(np.float32)); print(name, len(ids), "pictures", flush=True)


def run():
    eye(sorted(i for i, t in ours().items() if states_two(t)), "ours"); g = OUT / "git.json"
    if not g.exists():
        import drafts
        cache.save_json({i: norm(t) for i, t in drafts.git(sorted(data.ids("A") + data.ids("B")), config.device(), 16).items()}, g); print("GIT done", flush=True)
    eye(sorted(i for i, t in cache.load_json(g).items() if states_two(t)), "git")


class Seen:
    """verb_system.Eye from a file"""
    def __init__(self, f):
        z = np.load(f); self.at = {str(n): k for k, n in enumerate(z["names"])}; self.p = {str(i): 1 / (1 + np.exp(-x)) for i, x in zip(z["ids"], z["logits"].astype(np.float64))}


def edits():
    import number_word as N
    T = {}
    for name, D in (("ours", ours()), ("git", cache.load_json(OUT / "git.json"))):
        e = Seen(OUT / f"eye_{name}.npz"); D = {i: D[i] for i in e.p}; new = N.repair(D, e, M, set()); q = {i: t for i, t in new.items() if t != D[i]}; print(name, "state two", len(D), "changed", len(q)); T |= {f"{name}|{i}": dict(B0=D[i], number=t) for i, t in q.items()}
    return T


def sheets():
    import shutil

    import exam_judge as E
    import judge_distinct as J
    import named
    T = edits(); p = OUT / "texts.json"; cache.save_json(T, p); [print("  ", v["B0"], "->", v["number"]) for v in list(T.values())[::max(len(T) // 14, 1)]]; named.fetch = lambda ids: None; J.make("fresh_two", str(p), "B0", "number"); o = ROOT / "output/judge/fresh_two"; v = o.with_name("fresh_two_view"); shutil.copytree(o / "sheets", v / "sheets"); n = len(cache.load_json(o / "key.json")["items"]); (v / "JUDGE.md").write_text((E.HERE / "JUDGE.md").read_text().rstrip() + "\n\n" + E.RULES + E.SCORE_RULES.replace("LAST", str(n))); print(n, "images", len(list((v / "sheets").iterdir())), "sheets")


def read():
    R, Z = {}, {}
    for name, tag, old in (("new pictures", "fresh_two", "B0"), ("first round", "final_two", "LCR")):
        K, L = cache.load_json(ROOT / f"output/judge/{tag}/key.json")["items"], json.loads((ROOT / f"output/judge/{tag}_view/labels.json").read_text()); assert all(set(L[str(m + 1)]) == set(k["printed"]) for m, k in enumerate(K)); Z[name] = [(k["id"], L[str(m + 1)][k["letters"]["number"]], L[str(m + 1)][k["letters"][old]], k["key"].split("|")[0]) for m, k in enumerate(K)]
    Z["both rounds"] = Z["new pictures"] + Z["first round"]; Z |= {f"new, {s}": [z for z in Z["new pictures"] if z[3] == s] for s in ("ours", "git")}
    for name, z in Z.items():
        d = np.array([a["score"] - b["score"] for _, a, b, _ in z], float); _, g = np.unique([q[0] for q in z], return_inverse=True); w = np.random.default_rng(415).multinomial(g.max() + 1, np.full(g.max() + 1, 1 / (g.max() + 1)), 5000)[:, g]; ab = [sum(q[k]["absent"] for q in z) for k in (2, 1)]
        R[name] = r = dict(n=len(d), better=int((d > 0).sum()), worse=int((d < 0).sum()), tie=int((d == 0).sum()), mean=round(float(d.mean()), 2), ci95=np.quantile(w @ d / np.maximum(w.sum(1), 1), [.025, .975]).round(2).tolist(), absent=ab); r["pass"] = bool(len(d) >= 30 and r["better"] >= 2 * r["worse"] and r["ci95"][0] > 0 and ab[1] - ab[0] <= .05 * len(d)); print(name, r)
    R["gate"] = R["new pictures"]["pass"] and R["both rounds"]["pass"]; print("GATE", R["gate"]); cache.save_json(R, HERE / "judged_fresh_two.json")


if __name__ == "__main__":
    dict(run=run, sheets=sheets, read=read)[sys.argv[1]]()
