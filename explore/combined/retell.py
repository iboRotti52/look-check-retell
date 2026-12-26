"""Retell, last step: tell the image again (protocol, "Yeniden anlatma"). GPU for `write`.

    python explore/combined/retell.py --split coco0 ...           # doubted claims of A_<split>_lcr4 -> out/retell_<split>.json
    python explore/combined/retell.py --law dev|rehearsal|test    # the same for the git, n1 and n2 drafts -> out/retell_law_<split>.json
For an image with a doubted word: 50 captions of the frozen captioner and its own draft; Check gives every object in them one belief, its gate on the
detector's score over the whole image and the share of draws (both belong to the image and the word, not to one caption); `retell` is the most probable caption in which every object is believed. Comparisons on the same captions: `retell_ev`, the
highest expected U, `likely`, the most probable caption without the doubted word (no belief about other objects), and `tlc`, the caption whose least confident object word is the most confident (after Petryk et al., 2305.07021).
"""
import argparse
import sys
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; E = HERE.parent
sys.path[:0] = [str(HERE), str(E / "learned"), str(E / "zoom"), str(E / "evidence"), str(HERE.parents[1]), str(HERE.parents[1] / "scripts")]
import compare as C  # noqa: E402
from lcr import cache, chair, coco, config, data, trust  # noqa: E402

OUT, P, DRAWS = HERE / "out", config.CACHE / "pipeline", 50
KEYS = ("retell", "retell_ev", "tlc", "likely")


def seed(i):
    """The published draws of the COCO splits use the image number; other names are hashed."""
    n = i.split("_")[1] if i.startswith("coco") else ""; return config.SEED + 5 * 10**6 + (int(n) if n.isdigit() else zlib.crc32(i.encode()) % 10**8)


def logit(p):
    p = min(max(float(p), 1e-6), 1 - 1e-6); return float(np.log(p / (1 - p)))


def beliefs(claims):
    """claims: [(object, logit)] over all captions of one image. -> {object: P(right)} from the mean logit."""
    S = {}
    for o, s in claims:
        S.setdefault(o, []).append(s)
    return {o: float(1 / (1 + np.exp(-np.mean(s)))) for o, s in S.items()}


def expected(draft, new):
    """Expected U of writing `new` instead of the draft; {object: P(right) or None}, an object without a belief counts as nothing."""
    return sum(1 - 2 * p for o, p in draft.items() if o not in new and p is not None) + sum(2 * p - 1 for o, p in new.items() if o not in draft and p is not None)


def pick(texts, P, draft, said, lp):
    home = said(draft); G = {t: expected({o: P.get(o) for o in home}, {o: P.get(o) for o in said(t)}) for t in texts}; G[draft] = 0.
    top = max(G.values()); return draft if top <= 1e-9 else max((t for t in G if G[t] > top - 1e-9), key=lambda t: lp.get(t, -9.))


def consistent(texts, P, draft, said, lp):
    free = [t for t in texts if t != draft and all(P.get(o, 1.) >= .5 for o in said(t))]; return max(free, key=lambda t: lp.get(t, -9.)) if free else draft


def choose(texts, claims, draft, word, said, lp, gate):
    """texts: normalised captions of the pool; claims: [(caption, object, margin of the gate, share, word log-probability)]. -> {key: caption or ''}"""
    B = beliefs([(o, logit(trust.p_supported(gate, [dict(margin=m, share=s)[f] for f in gate["features"]]))) for _, o, m, s, _ in claims]); ok = [t for t in texts if not C.broken(t, draft)]; weak = {}
    for t, _, _, _, q in claims:
        weak[t] = min(weak.get(t, 0.), q)
    out = dict(retell=consistent(ok, B | {word: 0.}, draft, said, lp), retell_ev=pick(ok, B, draft, said, lp), tlc=max([draft, *ok], key=lambda t: (weak.get(t, -9.), lp.get(t, -9.))),
               likely=max([t for t in ok if word not in said(t)] or [draft], key=lambda t: lp.get(t, -9.)))
    return {k: "" if t == draft else t for k, t in out.items()}


class Teller:
    def __init__(self):
        from claim_features import Extractor
        self.X = Extractor(); self.cap = self.X.cap; self.metric = self.X.metric; self.seen = {}

    def said(self, t):
        return self.seen.setdefault(t, frozenset(self.metric.mentions(t)))

    def pool(self, i, own, share):
        """Captions of the image with their log-probability, and every judgeable claim in them."""
        import torch
        from draws import log_prob
        from claim_features import SAMPLING
        from zoom import encode
        cap, im = self.cap, data.load_image(i)
        with torch.no_grad():
            emb, prop = encode(cap, [im]).float(), self.X.det.proposals([im])[0]; torch.manual_seed(seed(i)); enc = emb.repeat_interleave(DRAWS, 0)
            seq = cap.model.text_decoder.generate(input_ids=torch.full((DRAWS, 1), cap.bos, dtype=torch.long, device=cap.dev), encoder_hidden_states=enc, encoder_attention_mask=torch.ones(enc.shape[:2], dtype=torch.long, device=cap.dev),
                                                  do_sample=True, max_new_tokens=30, min_new_tokens=5, eos_token_id=cap.sep, pad_token_id=cap.pad, **SAMPLING["n1"])
            texts = list(dict.fromkeys([own, *cap.decode(seq)])); lp = log_prob(cap, emb, texts); self.X.rows = []; self.X.claims(i, {str(k): t for k, t in enumerate(texts)}, emb, prop, share, set())
        rows, self.X.rows = self.X.rows, []; return {C.words(t): v for t, v in zip(texts, lp)}, [(C.words(texts[int(r["source"])]), r["obj"], r["veto"], r["scalars"][1], r["scalars"][2]) for r in rows]


def write(jobs, own, shares, gate, path):
    """jobs: [(key, image, draft, class, COCO object)]."""
    T, out, made = Teller(), {}, {}
    for n, (key, i, draft, cls, word) in enumerate(sorted(jobs, key=lambda j: j[1])):
        made = made if i in made else {i: T.pool(i, own[i], shares[i])}; lp, claims = made[i]; out[key] = choose(sorted(lp), claims, C.words(draft), word, T.said, lp, gate)
        if n % 40 == 0:
            print(path.name, n, "/", len(jobs), flush=True)
    path.parent.mkdir(exist_ok=True); cache.save_json(out, path)


def doubted(T, gates):
    """Every claim that a system of final.py may ask to be retold."""
    import dev as V
    import gatekeeper as K
    J = set()
    for g in gates:
        todo = C.worst(T, K.p_right(g, T)); J |= set(todo.values()) | set(V.lowest(T, len(todo)).values())
    return sorted(J)


def main():
    import final as F
    import gatekeeper as K
    import law
    ap = argparse.ArgumentParser(); ap.add_argument("--split", nargs="+", default=[]); ap.add_argument("--law", choices=["fit", "dev", "rehearsal", "test"]); a = ap.parse_args(); coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); clean = cache.load_json(HERE / "gate_clean.json")
    read = lambda s: ({r["id"]: r["draft"] for r in cache.load_json(P / f"A_{s}_lcr4.json")}, {i: v["sample"] for i, v in cache.load_json(P / f"A_{s}_lcr4_cons.json").items()})
    for s in a.split:
        config.require_frozen(s); path = OUT / f"retell_{s}.json"
        if path.exists():
            continue
        rows, T, _ = F.load([s], metric); drafts = {r["id"]: r["draft"] for r in rows}; own, shares = read(s.split("-")[0])          # another captioner's draft is retold by ours
        write([(f"{T[j]['id']}|{T[j]['cls']}", T[j]["id"], drafts[T[j]["id"]], T[j]["cls"], T[j]["obj"]) for j in doubted(T, [K.gate(g) for g in ("stack", "clean", "vqa")])], own, shares, clean, path)
    if a.law:
        shards = law.shards(a.law); config.require_frozen(*shards); path, own, shares, jobs = OUT / f"retell_law_{a.law}.json", {}, {}, []
        for s in shards:
            o, q = read(s); own |= o; shares |= q
        from human_gate import coco_object
        for src in ("git", "n1", "n2"):
            T, p, rows = law.doubts(src, metric, K.gate(), a.law); jobs += [(f"{src}|{i}|{T[j]['cls']}", i, rows[i]["draft"], T[j]["cls"], coco_object(rows[i]["draft"], dict(cls=T[j]["cls"]), metric)) for i, j in C.worst(T, p).items()]
        path.exists() or write(jobs, own, shares, clean, path)


if __name__ == "__main__":
    main()
