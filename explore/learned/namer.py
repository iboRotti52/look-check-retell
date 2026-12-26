"""Retell's first step: Look finds the place, the trained eye names it, only the doubted noun changes. Protocol: "Zincirin dev sınavı".

    python explore/learned/namer.py fit | dev      # -> chain_sources.json, explore/combined/out/chain4_<split>.json for the blind judge
    python explore/learned/namer.py write cocodev0 cocodev0-git ...      # texts of every claim of stored drafts -> explore/combined/out/eye_<stem>.json
The step is used when the eye gives another COCO name at least P >= .5, more than the claimed name and the caption does not already name that object. Otherwise today's steps run.
"""
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE), str(HERE.parent / "combined"), str(HERE.parent / "evidence"), str(ROOT), str(ROOT / "scripts")]
import gatekeeper as K  # noqa: E402
import law  # noqa: E402
import probe_report as R  # noqa: E402
from human_gate import coco_object  # noqa: E402
from look_referent import human_boxes  # noqa: E402
from lcr import cache, chair, coco, config  # noqa: E402

C, FLOOR, TODAY = law.C, .5, ("re_look", "cut", "retell")
PLACES = ("look3", "kin", "det", "elsewhere")                                # kin: look3 whose name must be of the same COCO supercategory


class Namer:
    def __init__(self, shards, metric):
        self.names, self.row, self.box, self.S, _ = R.eyes(shards); self.metric = metric; self.kind = human_boxes(metric)[1]

    def __call__(self, record, cls, place="look3", rng=None, siblings=False):
        """(caption or "", name, probability) for one doubted claim of a record."""
        word = coco_object(record["draft"], dict(cls=cls), self.metric); claim = next(c for c in record["claims"] if c["cls"] == cls); reg = [(g["box"], g.get("attention_weight", 1.)) for g in claim["rec_att"].get("regions") or []]
        if not reg or word not in self.names:
            return "", "", 0.
        n = self.row[record["id"]]; s = R.view({e: self.S[e][n] for e in R.EYES}, self.box[n], place, reg, self.names.index(word), rng, None)["eye"]; new = R.other(s, self.names, word); p = float(np.exp(s[self.names.index(new)]))
        use = p >= FLOOR and (not siblings or self.kind.get(new) == self.kind.get(word)) and s[self.names.index(new)] > s[self.names.index(word)] and new not in self.metric.mentions(record["draft"]); return (C.words(R.swap(record["draft"], word, new, self.metric)) if use else ""), new, p


def main(split):
    coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); ev = runpy.run_path(str(ROOT / "scripts/55_coco_chair.py"), run_name="coco_chair"); namer = Namer(split, metric); gate = K.gate(); rng = np.random.default_rng(415)
    told, W, X, missing, texts, out, D = law.told(split), cache.load_json(law.OUT / f"law_{split}.json"), cache.load_json(law.N.OUT / "named_texts.json"), 0, {}, {}, []
    cut = {(i, c): v["text"].get("cut") for n in law.L.names("fit") for i, q in cache.load_json(HERE.parent / "zoom/out" / f"zoom_{n}.json").items() for c, v in q.items()} if split == "fit" else {}
    for src in law.SOURCES if split == "dev" else ("beam", "n1", "n2"):
        T, p, rows = law.doubts(src, metric, gate) if split == "dev" else law.fit_beam(metric, gate) if src == "beam" else law.doubts_fit(src, metric, gate); old = law.texts_beam_git(src) if split == "dev" and src in ("beam", "git") else lambda i, c: dict(re_look=X[f"fit|{i}|{c}"]["re_look"], cut=cut.get((i, c)))
        draft = {i: C.words(r["draft"]) for i, r in rows.items()}; cap = {a: {} for a in ("today", *PLACES)}; used = dict.fromkeys(PLACES, 0)
        for i, j in C.worst(T, p).items():
            c = T[j]["cls"]
            try:
                t = dict(W.get(f"{src}|{i}|{c}") or old(i, c), retell=told.get(f"{src}|{i}|{c}")); cap["today"][i] = C.words(C.cascade(draft[i], c, t, TODAY))
            except KeyError:
                missing += 1; continue
            for q in PLACES:
                new = namer(rows[i], c, "look3" if q == "kin" else q, rng, q == "kin")[0]; cap[q][i] = C.words(C.cascade(draft[i], c, dict(t, eye=new), ("eye", *TODAY))); used[q] += bool(new) and cap[q][i] == new
            texts[f"{src}|{i}"] = dict(draft=draft[i], today=cap["today"][i], kin=cap["kin"][i], chain=cap["look3"][i], right=bool(T[j]["right"]))
        ids = list(cap["today"]); man = {i: coco.row(i) for i in ids}; u = {a: C.utility(ev["score_captions"](v, {i: draft[i] for i in v}, man, metric)) / len(draft) for a, v in cap.items()}; out[src] = dict(doubted=len(ids), named=used, U={a: round(float(v.sum()), 3) for a, v in u.items()}); D += [(i, *(v[k] for v in u.values())) for k, i in enumerate(ids)]; print(src, out[src])
    ims, g = np.unique([d[0] for d in D], return_inverse=True); A = np.array([d[1:] for d in D]) / len(out); w = np.random.default_rng(415).multinomial(len(ims), np.full(len(ims), 1 / len(ims)), 4000)[:, g]; col = {a: k for k, a in enumerate(("today", *PLACES))}
    out["pooled"] = {f"{a} - {b}": [round(float((A[:, col[a]] - A[:, col[b]]).sum()), 3), *np.quantile(w @ (A[:, col[a]] - A[:, col[b]]), [.025, .975]).round(3).tolist()] for a, b in (("look3", "today"), ("kin", "today"), ("det", "today"), ("look3", "det"), ("look3", "elsewhere"))}; out["without edits"] = missing; print("pooled", out["pooled"], "| without edits", missing)
    per = {i: 0. for i in ims}
    for d in D:
        per[d[0]] += (d[1 + col["look3"]] - d[1]) / len(out["pooled"] and [s for s in out if s in law.SOURCES])
    out["per image"] = per; dst = HERE / "chain_sources.json"; cache.save_json((cache.load_json(dst) if dst.exists() else {}) | {split: out}, dst); cache.save_json(texts, law.OUT / f"chain4_{split}.json"); print(sum(v["today"] != v["chain"] for v in texts.values()), "captions differ")
    for k, v in texts.items():
        v["today"] != v["chain"] and split == "fit" and not k.startswith("beam") and print("  ", "R" if v["right"] else "W", v["draft"], "=>", v["chain"], "| today:", v["today"])


def write(stems):
    """{image|class: {eye, eye_kin, eye_det, eye_else}} for all claims; which of them are doubted is decided later. Drafts of other captioners share the boxes of the image."""
    config.require_frozen(*(s.split("-")[0] for s in stems)); coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt")
    for stem in stems:
        namer, rng, out = Namer([stem.split("-")[0]], metric), np.random.default_rng(415), {}
        for r in cache.load_json(law.P / f"A_{stem}_lcr4.json"):
            for c in r["claims"]:
                if coco_object(r["draft"], c, metric) is not None:
                    out[f"{r['id']}|{c['cls']}"] = dict(eye=namer(r, c["cls"])[0], eye_kin=namer(r, c["cls"], siblings=True)[0], eye_det=namer(r, c["cls"], "det")[0], eye_else=namer(r, c["cls"], "elsewhere", rng)[0])
        cache.save_json(out, law.OUT / f"eye_{stem}.json"); print(stem, len(out), "claims,", sum(bool(v["eye"]) for v in out.values()), "with a name")


if __name__ == "__main__":
    write(sys.argv[2:]) if sys.argv[1] == "write" else main(sys.argv[1])
