"""Is what the caption says of its person true of ONE person? (protocol, "Doğru şey, yanlış kişi"). The eyes that see the whole picture cannot tell: the red uniform is there, the little boy is there, but the uniform is the guard's.

    Look    the person at whom the captioner looked when it wrote the person's word (the detector's person box with the most of that attention; without a Look box the largest person)
    Check   the person cut out alone; the captioner itself is asked which of a closed set it would say of that cut-out: man/woman/boy/girl, each colour for a named garment, each rival of the action. Doubted if the logs of the shares of the caption's own words add up to less than BAR
    Retell  30 captions told from Look's cut-out and 50 from the whole picture; kept are those whose words fit one and the same person (GOOD) and in which the other eyes believe everything; the choice as everywhere (one_repair.choose)
Only captions with at least two such words, in pictures with at least two persons.

    python explore/learned/one_person.py --stems B B-git [--boxes train]      # GPU, resumes -> explore/combined/out/person_<stem>.json
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(ROOT / d) for d in ("explore/roots/eylem_sayi", "explore/zoom", "explore/combined", "explore/learned", "")]
import verb_system as VS  # noqa: E402
import verbs as V  # noqa: E402
from lcr import cache, claims, coco, config, data, pipeline  # noqa: E402
from lcr.vocab import CLASS_INDEX  # noqa: E402

BAR, GOOD, SEEN, MOST = -4., -2., .08, 6                      # BAR and GOOD from the pilot on 71 judged captions of Flickr8k validation (one_person_look.py); fixed before the test on half B
PEOPLE = ("man", "woman", "boy", "girl"); COLOURS = ("red", "blue", "green", "yellow", "orange", "pink", "purple", "black", "white", "brown", "gray")
WEAR = set("shirt jacket sweater vest dress suit uniform outfit costume swimsuit shorts pants jeans hat helmet coat top skirt jersey hoodie cap tie robe".split()); toks = lambda t: re.findall(r"[a-z]+", t.lower())


def questions(t):
    """[[texts, index of the caption's own]]: what the caption says of its first person, each against its rivals"""
    w = toks(t); at = next((k for k, x in enumerate(w) if x in PEOPLE), None)
    if at is None or w[at + 1:at + 2] == ["and"]:
        return []
    who = w[at]; Q = [([f"a {p}" for p in PEOPLE], PEOPLE.index(who))]; end = next((k for k, x in enumerate(w) if k > at and x in (*PEOPLE, "people", "men", "women", "children", "dog")), len(w))
    for k in range(at + 1, end):
        if w[k] in COLOURS and (g := next((x for x in w[k + 1:k + 4] if x in WEAR), None)):
            Q.append(([f"a {who} in a {c} {g}" for c in COLOURS], COLOURS.index(w[k])))
    a = next((a for a in VS.W.actions(" ".join(w)) if at < a["at"] < end), None)
    if a and (r := [f for u in sorted(V.rivals(a["lemma"])) if (f := VS.inflect(u, a["word"]))]):
        Q.append(([f"a {who} is {x}" for x in dict.fromkeys([a["word"], *r])], 0))
    return Q


def people(split):
    """{image: [person boxes, 0..1]} from the detector's stored proposals"""
    z = np.load(config.CACHE / f"owl/{split}.npz"); z = {k: z[k] for k in ("count", "boxes", "embeds", "shift", "scale")}; Q = pipeline.class_queries()[[CLASS_INDEX[p] for p in ("man", "woman", "boy", "girl", "child", "person") if p in CLASS_INDEX]].astype(np.float32); Q /= np.linalg.norm(Q, axis=1, keepdims=True); out = {}
    for n, c in enumerate(z["count"]):
        e = z["embeds"][n, :c].astype(np.float32); e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-9; s = (1 / (1 + np.exp(-((e @ Q.T + z["shift"][n, :c, None]) * z["scale"][n, :c, None])))).max(1); keep = []
        for k in np.argsort(-s):
            b = z["boxes"][n, k].astype(float)
            if s[k] < SEEN or len(keep) == MOST:
                break
            if area(b) > .01 and all(inter(b, o) / (min(area(b), area(o)) + 1e-9) < .7 for o in keep):
                keep.append(b.tolist())
        out[data.image_id(split, n)] = keep
    return out


area = lambda b: (b[2] - b[0]) * (b[3] - b[1]); inter = lambda a, b: max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])); iou = lambda a, b: inter(a, b) / (area(a) + area(b) - inter(a, b) + 1e-9)


def looked_at(record, text, P):
    """(index of the person at whom the captioner looked when it wrote the person's word, whether Look decided)"""
    w = next(x for x in toks(text) if x in PEOPLE)
    for c in record["claims"]:
        if c.get("word") == w and (G := [(g["box"], g.get("attention_weight", 1)) for g in c["rec_att"].get("regions", [])] or ([(c["rec_att"]["box"], 1)] if c["rec_att"].get("box") else [])):
            v = [sum(a * inter(g, b) / (area(g) + 1e-9) for g, a in G) + .3 * max(iou(g, b) for g, _ in G) for b in P]
            if max(v) > .05:
                return int(np.argmax(v)), True
            break
    return int(np.argmax([area(b) for b in P])), False


def cut(im, b):
    W, H = im.size; mx, my = .12 * (b[2] - b[0]), .08 * (b[3] - b[1]); return im.crop((int(max(0, b[0] - mx) * W), int(max(0, b[1] - my) * H), int(min(1, b[2] + mx) * W), int(min(1, b[3] + my) * H)))


class Asker:
    """The captioner's shares for closed sets of phrases, person by person; every phrase is scored once per picture."""
    def __init__(self, cap, im, P):
        from zoom import encode
        self.cap, self.E, self.known = cap, encode(cap, [cut(im, b) for b in P]).float(), {}

    def shares(self, text):
        """[(kind, own word, [log share of the own word per person], [best rival per person], [its log share])]"""
        self.fits([text]); out = []
        for X, own in questions(text):
            v = np.stack([self.known[x] for x in X]); v = v - np.logaddexp.reduce(v, 0); r = v.copy(); r[own] = -np.inf; b = r.argmax(0); word = lambda x: x.split()[4] if " in a " in x else x.split()[-1]; out.append(("colour" if " in a " in X[0] else "action" if " is " in X[0] else "person", word(X[own]), v[own].round(3).tolist(), [word(X[k]) for k in b], [round(float(r[k, j]), 3) for j, k in enumerate(b)]))
        return out

    def fits(self, texts):
        """{text: [sum of log shares, one per person]}"""
        from draws import log_prob
        Q = {t: questions(t) for t in texts}; new = [x for x in dict.fromkeys(x for q in Q.values() for X, _ in q for x in X) if x not in self.known]
        if new:
            h = [claims.hyphen(x) for x in new]; n = np.array([len(self.cap.tok(x)["input_ids"]) - 1 for x in h]); L = np.stack([np.array(log_prob(self.cap, e[None], h, 256 if self.cap.dev.type == "cuda" else 24)) * n for e in self.E], 1); self.known |= dict(zip(new, L))
        def one(q):
            s = np.zeros(len(self.E))
            for X, own in q:
                v = np.stack([self.known[x] for x in X]); s += v[own] - np.logaddexp.reduce(v, 0)
            return s.round(3).tolist()
        return {t: one(q) for t, q in Q.items()}


def shares(stem, boxes, W):
    """Only the questions, for the repair of one word -> shares_<stem>.json"""
    import torch
    n, out = VS.Y.C.words, {}
    for r in cache.load_json(VS.Y.P / f"A_{stem}_lcr4.json"):
        i, t = r["id"], n(r["draft"])
        if len(boxes.get(i, [])) >= 2 and len(questions(t)) >= 2:
            with torch.no_grad():
                a = Asker(W.cap, W.image(i)[0].convert("RGB"), boxes[i]); k, by = looked_at(r, r["draft"], boxes[i]); out[i] = dict(draft=t, person=k, by_look=by, asked=a.shares(t), fits=a.fits([t])[t])
    cache.save_json(out, VS.Y.OUT / f"shares_{stem}.json"); print(stem, len(out), "asked", flush=True)


def run(stem, boxes, W):
    import torch
    from claim_features import SAMPLING
    from draws import log_prob
    dst = VS.Y.OUT / f"person_{stem}.json"; part = dst.with_suffix(".part")
    if dst.exists():
        return
    n = VS.Y.C.words; cap = W.cap; rec = {r["id"]: r for r in cache.load_json(VS.Y.P / f"A_{stem}_lcr4.json")}; J = [i for i, r in sorted(rec.items()) if len(boxes.get(i, [])) >= 2 and len(questions(r["draft"])) >= 2]; out = cache.load_json(part) if part.exists() else {}; print(stem, len(rec), "captions,", len(J), "about a person among several", flush=True)
    for m, i in enumerate(J):
        if i in out:
            continue
        with torch.no_grad():
            im, full = W.image(i); t = n(rec[i]["draft"]); ask = Asker(cap, im.convert("RGB"), boxes[i]); s = ask.fits([t])[t]; k, by = looked_at(rec[i], rec[i]["draft"], boxes[i]); out[i] = v = dict(draft=t, person=k, by_look=by, fits=s)
            if s[k] < BAR:
                def told(e, k, seed):
                    torch.manual_seed(seed); e = e.repeat_interleave(k, 0); return [n(x) for x in cap.decode(cap.model.text_decoder.generate(input_ids=torch.full((k, 1), cap.bos, dtype=torch.long, device=cap.dev), encoder_hidden_states=e, encoder_attention_mask=torch.ones(e.shape[:2], dtype=torch.long, device=cap.dev), do_sample=True, max_new_tokens=30, min_new_tokens=5, eos_token_id=cap.sep, pad_token_id=cap.pad, **SAMPLING["n1"]))]
                own, near = told(full, 50, W.R.seed(i)), told(ask.E[k:k + 1], 30, W.R.seed(i) + 1); T = list(dict.fromkeys([t, *own, *near])); lp = log_prob(cap, full, [claims.hyphen(x) + "." for x in T]); f = ask.fits(T); v["pool"] = {x: dict(lp=round(float(p), 4), fits=f[x], near=x not in own) for x, p in zip(T, lp)}
        if m % 100 == 0:
            cache.save_json(out, part); print(stem, m, "/", len(J), flush=True)
    cache.save_json(out, part); part.rename(dst); print(stem, "done:", len(out), "asked,", sum("pool" in v for v in out.values()), "doubted", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stems", nargs="+", required=True); ap.add_argument("--boxes"); ap.add_argument("--shares", action="store_true"); a = ap.parse_args(); config.require_frozen(*(s.split("-")[0] for s in a.stems)); coco.register(); W = VS.Y.Writer()
    for s in a.stems:
        (shares if a.shares else run)(s, people(a.boxes or s.split("-")[0]), W)
