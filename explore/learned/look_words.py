"""Look against the detector where the eye knows nothing: words outside the 80 COCO objects (protocol, "Look'un sınavı"). No label is read.

    python explore/learned/look_words.py write      # GPU -> explore/combined/out/look_words.json
    python explore/learned/look_words.py sheets     # -> output/judge/look_words, then judge_distinct.py score look_words
    python explore/learned/look_words.py decide     # the registered gates -> look_words_result.json
Three rewrites with one prefix and one decoder: the full image and Look's place enlarged, the full image and the detector's place for the word, the full image alone.
"""
import sys
import zlib

import numpy as np

import eye_system as Y
from lcr import cache, chair, claims, coco, config
from lcr.vocab import CLASS_INDEX

DST, STEMS, ARMS = Y.OUT / "look_words.json", ("cocofit0-n1", "cocofit1", "cocofit2"), ("draft", "full", "det", "look")


def overlap(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1]); i = max(w, 0) * max(h, 0); area = lambda q: max(q[2] - q[0], 0) * max(q[3] - q[1], 0); return i / max(area(a) + area(b) - i, 1e-9)


def eligible(row, metric):
    """Things of our word list that are no COCO object, in a fixed random order."""
    q = [c for c in row["claims"] if c["kind"] == "thing" and not metric.mentions(c["word"]) and not metric.mentions(c["cls"])]; return sorted(q, key=lambda c: zlib.crc32(f"{row['id']}|{c['cls']}".encode()))


def write():
    import torch
    import zoomed as Z
    from lcr import look, look_v4
    from lcr.region_evidence import candidates, proposal_logits
    config.require_frozen(*(s.split("-")[0] for s in STEMS)); coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); W, B = Y.Writer(), Y.E.belief(); cap, X, out, n = W.cap, W.X, {}, dict(images=0, eye=0, broken=0, no_word=0, no_place=0, same_place=0)
    for stem in STEMS:
        z = np.load(config.CACHE / "learned" / f"tag_{stem.split('-')[0]}.npz"); names = list(map(str, z["names"])); seen = {str(i): dict(zip(names, map(float, v))) for i, v in zip(z["ids"], z["logits"])}; rows = sorted(cache.load_json(Y.P / f"A_{stem}_lcr4.json"), key=lambda r: r["id"]); doubted = Y.pick({r["id"]: r["draft"] for r in rows}, seen, metric, B, np.random.default_rng(0))[1]
        for k, r in enumerate(rows):
            n["images"] += 1; bad = "eye" if r["id"] in doubted else "broken" if Y.spelling.broken(r["draft"], W.words) is not None else None; Q = eligible(r, metric)
            if bad or not Q:
                n[bad or "no_word"] += 1; continue
            with torch.no_grad():
                im, full = W.image(r["id"]); ids, mask = cap.encode_captions([r["draft"]]); attn, _ = cap.cross_attention(full, ids.to(cap.dev)); ws, pos = cap.word_alignment(ids[0])
                if ws != claims.words(r["draft"]):
                    n["no_place"] += 1; continue
                prop = X.det.proposals([im])[0]; lg = proposal_logits(prop, X.checker.queries); hit = None
                for c in Q:
                    if [w for w, p in zip(ws, pos) if p == c["pos"]] != [c["word"]]:
                        n["no_place"] += 1; continue
                    m = look.smooth_map(look_v4.attention_map(attn[0], c["pos"], int(mask.sum()) - 1, X.heads), X.sigma); top, _ = candidates(m, prop, "thing", W.rule); j = int(lg[:, CLASS_INDEX[c["cls"]]].argmax())
                    if len(top) and overlap(prop["boxes"][top[0]], prop["boxes"][j]) < .3:
                        hit = c, prop["boxes"][top[0]], prop["boxes"][j], float(lg[j, CLASS_INDEX[c["cls"]]]); break
                if hit is None:
                    n["same_place"] += 1; continue
                c, a, b, s = hit; pre = [cap.bos, *cap.tok(claims.hyphen(" ".join(Z.locked(r["draft"], c["cls"]))), add_special_tokens=False)["input_ids"]]; e = dict(full=Z.finish(cap, full, [pre])[0])
                for arm, box in (("look", a), ("det", b)):
                    view = Z.boxes(dict(id=r["id"], claims=[]), dict(cls=c["cls"], rec_att=dict(regions=[dict(box=[float(v) for v in box])])), im.size, Z.MARGIN)[0]["look"]; e[arm] = Z.finish(cap, torch.cat([full, Z.encode(cap, [Z.crop(im, Z.square(view, im.size, Z.MARGIN))]).float()], 1), [pre])[0]
            out[f"{stem}|{r['id']}"] = dict(word=c["word"], cls=c["cls"], score=s, look_box=[float(v) for v in a], det_box=[float(v) for v in b], draft=Y.C.words(r["draft"]), **{k: Y.C.words(v) for k, v in e.items()})
            if len(out) % 50 == 0:
                print(stem, k, "/", len(rows), len(out), flush=True)
    cache.save_json(out, DST); print(n, len(out), "eligible,", sum(v["look"] != v["det"] for v in out.values()), "with different repairs")


def sheets():
    import judge_distinct as J
    D = {k: v for k, v in cache.load_json(DST).items() if v["look"] != v["det"]}; keep = sorted(D); keep = [keep[i] for i in sorted(np.random.default_rng(415).permutation(len(keep))[:200])]; cache.save_json({k: D[k] for k in keep}, Y.OUT / "look_words_judged.json"); J.make("look_words", str(Y.OUT / "look_words_judged.json"), "draft", "full", "det", "look")


def decide():
    from scipy.stats import binomtest
    import judge_distinct as J
    out = config.ROOT / "output/judge/look_words"; Q, L, D = cache.load_json(out / "key.json"), cache.load_json(out / "labels.json"), cache.load_json(DST); K = Q["items"]; s = {a: np.array([L[str(n + 1)][k["letters"][a]]["score"] for n, k in enumerate(K)]) for a in ARMS}; low = np.array([D[k["key"]]["score"] for k in K]); R = J.tally(K, L, Q["arms"])
    d = s["look"] - s["det"]; w, l = int((d > 0).sum()), int((d < 0).sum()); g = dict(decisive=w + l, wins=w, losses=l, p=round(float(binomtest(w, w + l).pvalue), 4), over_draft=int((s["look"] > s["draft"]).sum() - (s["look"] < s["draft"]).sum()), over_full=int((s["look"] > s["full"]).sum() - (s["look"] < s["full"]).sum())); q = d[low < np.median(low)]
    R |= dict(gates=g, LOOK_HELPS=bool(w + l >= 90 and w > l and g["p"] < .05 and g["over_draft"] > 0 and g["over_full"] > 0), least_supported_half=[int((q > 0).sum()), int((q < 0).sum())]); [print(k, v) for k, v in R.items()]; cache.save_json(R, config.ROOT / "explore/learned/look_words_result.json")


if __name__ == "__main__":
    dict(write=write, sheets=sheets, decide=decide)[sys.argv[1]]()
