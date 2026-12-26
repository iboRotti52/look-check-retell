"""Check from Flickr8k's own captions, second version (NOT.md): 96 things of our captioner's vocabulary, four kinds of answer instead of two, people judged against their rivals.

    python explore/flickr/check/fliceye.py train v2         # GPU, resumes -> data/cache/learned/curve/fliceye_v2/tagger.pt
    python explore/flickr/check/fliceye.py train plain      # the control: same things, same encoder, "nobody says it = it is not there"
    python explore/flickr/check/fliceye.py apply v2         # GPU -> .../fliceye_v2/tag_{B,validation}.npz
    python explore/flickr/check/fliceye.py system v2        # GPU -> .../out_fliceye_v2/sys_<stem>.json for the drafts of validation (ours and GIT)
    python explore/flickr/check/fliceye.py score            # CPU -> out/fliceye.json and out/final_texts_flickr_check.json for the blind judge
    python explore/flickr/check/fliceye.py judge            # sheets -> output/judge/final_flickr_check
Outputs of the eye: the things of nouns.py ("is it there"), then "?thing" for man, woman, boy, girl ("is this the word people use here").
Trained on halves A and B without the 500 pictures of thing_reader.held(); those calibrate it. No COCO picture, no box, no label of a judge in training.
"""
import sys
import types

import numpy as np

import count_things as K
import nouns as N
import thing_reader as X
import eye_curve as C
import tagger as T
from lcr import cache, chair, coco, config, data

EPOCHS, BS, WORKERS, LR = 3, 24, 8, 2e-4                      # five as in flickr_eye.py would take over 30 minutes on an L4; the same for both arms, set before any result
SILENCE, ONE, ELSEWHERE = .1, .8, .5                         # weight of a silent picture; of a thing that one of five says; of a said rival for people (another man may stand behind)
LOW, HIGH = .2, .5                                           # the rule of verb_system.py for a word and its rival, not tuned here
PEOPLE = [n for n in N.NAMES if N.KNOWN[n]["group"] == "people"]; ASKED = N.NAMES + ["?" + n for n in PEOPLE]
STEMS = ("validation", "validation-git")
THERE = dict(said=.964, near=.932, silent=.763, rival=.591)  # out/silence.json: how often a thing that our draft names is really there, by what the five people say
home = lambda arm: C.STORE / f"fliceye_{arm}"


def rival_share(name, captions):
    """Target and weight of "?name": people who say it among those who say it or a rival."""
    own = sum(bool(N.bag(t) & N.KNOWN[name]["own"]) for t in captions); r = frozenset().union(*[N.KNOWN[m]["own"] for m in N.RIVALS[name]]) - N.KNOWN[name]["own"] - N.KNOWN[name]["near"]; other = sum(bool(N.bag(t) & r) and not N.bag(t) & N.KNOWN[name]["own"] for t in captions)
    return own / max(own + other, 1), (own + other) / len(captions)


def cell(name, captions, named, arm):
    """(target, weight) of one output for one picture. named: our own draft of the picture names it."""
    if name[0] == "?":
        return rival_share(name[1:], captions) if arm == "v2" else (0., 0.)
    a, s = N.answer(name, captions)
    if arm == "plain":
        return float(a == "said"), 1.
    if a == "said":
        return 1., ONE if s < .3 else 1.
    if a == "near" or a == "silent" and named:               # 93% and 76% of these are there: no evidence against
        return 0., 0.
    return 0., (ELSEWHERE if name in PEOPLE else 1.) if a == "rival" else SILENCE


def labels(arm):
    """As tagger.rows_and_labels. A training cell holds target + 2 * (1 + 100 * weight), unpacked by rivaleye.loss; held-out cells are plain 0/1 and only reported."""
    held = X.held(); out = set(held); fit = [i for h in "AB" for i in data.ids(h) if i not in out]; draft = {r["id"]: set(N.claims(r["draft"])) for r in cache.load_json(config.CACHE / "pipeline/A_B_lcr4.json")}; Y = np.zeros((len(fit), len(ASKED)), np.float32)
    for r, i in enumerate(fit):
        c = tuple(data.references(i)); q = np.array([cell(n, c, n in draft.get(i, ()), arm) for n in ASKED]); Y[r] = q[:, 0] + 2 * (1 + np.rint(100 * q[:, 1]))
    H = np.array([[N.answer(n.strip("?"), tuple(data.references(i)))[0] == "said" for n in ASKED] for i in held], np.float32); print(len(fit), "pictures to learn from,", len(ASKED), "questions", flush=True); return [dict(id=i) for i in fit], Y, [dict(id=i) for i in held], H


def install(arm):
    import claim_features
    import torch
    from transformers import SiglipVisionModel
    F = torch.nn.functional

    def loss(s, y):                                          # as rivaleye.loss
        coded = y >= 2; w = torch.where(coded, ((y / 2).floor() - 1) / 100, torch.ones_like(y)); t = torch.where(coded, y - 2 * (y / 2).floor(), y); return (F.binary_cross_entropy_with_logits(s, t, reduction="none") * w).mean()

    def build():
        torch.manual_seed(415); return T.Tagger(SiglipVisionModel.from_pretrained(T.BACKBONE, revision=T.REVISION), len(ASKED))
    T.F = types.SimpleNamespace(binary_cross_entropy_with_logits=loss, scaled_dot_product_attention=F.scaled_dot_product_attention); home(arm).mkdir(parents=True, exist_ok=True); T.OUT = T.HERE = home(arm); T.names, T.rows_and_labels, T.build = lambda m: ASKED, lambda m: labels(arm), build; claim_features.train_image = lambda r: data.load_image(r["id"])


def read(arm, split):
    """{image: {question: logit}}"""
    z = np.load(home(arm) / f"tag_{split}.npz"); n = list(map(str, z["names"])); return {str(i): dict(zip(n, map(float, v))) for i, v in zip(z["ids"], z["logits"])}


def belief(arm):
    """[w, b] of P(there) = sigmoid(w logit + b), on what our drafts name in the 500 kept pictures. Truth is not known there, only its share by kind of answer (THERE), so the target is that share."""
    L, keep = read(arm, "B"), set(X.held()); q = [(L[i][n], THERE[a]) for i, n, a, *_ in K.claims_of("B") if i in keep]; x, y = map(np.array, zip(*q)); m, s = x.mean(), x.std(); w, b = C.logistic((x - m) / s, y); return float(w / s), float(b - w * m / s)


def judged(row, w, b):
    """{thing: P}: there, and for people also the word that people would use."""
    p = lambda v: float(1 / (1 + np.exp(-v))); P = {n: p(w * row[n] + b) for n in N.NAMES}
    for n in PEOPLE:
        if "?" + n in row and p(row["?" + n]) < LOW and max(p(row["?" + m]) for m in N.RIVALS[n]) >= HIGH:
            P[n] = min(P[n], p(row["?" + n]))
    return P


class Things:
    """nouns.py in the shape in which eye_system.py uses the CHAIR metric."""
    node = {w: n for n, c in N.KNOWN.items() for w in c["own"]}
    double = {}

    def mentions(self, text):
        return list(N.claims(text))

    def singular(self, w):
        return next((x for x in N.forms(w) if x in self.node), w)


def positions(metric, ws):
    """As offlist_extract.positions: thing -> index of its word in ws."""
    head = dict(bikini="suit", wetsuit="suit", cellphone="phone", dirtbike="bike", tshirt="shirt"); at = {n: next((ws.index(x) for x in (w, head.get(w)) if x in ws), None) for n, (_, w) in N.claims(" ".join(ws)).items()}; return {n: k for n, k in at.items() if k is not None}      # nouns.toks writes "bathing suit" as one word


def system(arm):
    import eye_system as Y
    import offlist_extract                                   # its folder is on the path only after eye_system
    offlist_extract.positions = positions; w, b = belief(arm); print("belief", w, b, flush=True); W = Y.Writer(); root = home(arm) / "as"; (root / "learned").mkdir(parents=True, exist_ok=True); Y.OUT = C.STORE / f"out_fliceye_{arm}"; Y.OUT.mkdir(exist_ok=True); L = read(arm, "validation"); ids = sorted(L); P = np.array([[judged(L[i], w, b)[n] for n in N.NAMES] for i in ids]); np.savez_compressed(root / "learned/tag_validation.npz", ids=np.array(ids), names=np.array(N.NAMES), logits=P.astype(np.float32)); Y.config = types.SimpleNamespace(CACHE=root)
    for s in STEMS:
        Y.run(s, W, Things(), float, False)                  # the file already holds P


def score():
    """Exam 1 (kept pictures of half B, answers of the blind reader) and the captions for exam 2 (blind judge, validation)."""
    from label_pilot import auc
    E = [(i, c) for i, c in X.items() if c["truth"] != "unclear"]; y = np.array([c["truth"] == "no" for _, c in E]); g = np.unique([i for i, _ in E], return_inverse=True)[1]; at = [np.flatnonzero(g == k) for k in range(g.max() + 1)]; r = np.random.default_rng(415); D = [np.concatenate([at[k] for k in r.integers(0, len(at), len(at))]) for _ in range(2000)]; R, S = {}, {}
    for arm in ("v2", "plain"):
        if (home(arm) / "tag_B.npz").exists():
            L, (w, b) = read(arm, "B"), belief(arm); S[arm] = np.array([judged(L[i], w, b)[c["thing"]] for i, c in E]); o = np.argsort(S[arm]); R[arm] = dict(claims=len(E), wrong=int(y.sum()), auroc=round(auc(S[arm], y), 3), ci95=np.quantile([auc(S[arm][k], y[k]) for k in D], [.025, .975]).round(3).tolist(), doubted=int((S[arm] < .5).sum()), doubted_wrong=int(y[S[arm] < .5].sum()), wrong_among_20_least=int(y[o[:20]].sum())); print(arm, R[arm])
    if len(S) == 2:
        R["v2 - plain"] = [round(auc(S["v2"], y) - auc(S["plain"], y), 3), *np.quantile([auc(S["v2"][k], y[k]) - auc(S["plain"][k], y[k]) for k in D], [.025, .975]).round(3).tolist()]; print("v2 - plain", R["v2 - plain"])
    v1 = C.STORE / "flickr_B.npz"                            # version 1 knows only COCO's 80 objects: the same claims, both eyes
    if v1.exists() and "v2" in S:
        metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); z = np.load(v1); n = list(map(str, z["names"])); V = {str(i): x for i, x in zip(z["ids"], z["logits"])}; both = [k for k, (i, c) in enumerate(E) if c["thing"] not in PEOPLE and set(metric.mentions(c["word"])) - {"orange"}]; s = np.array([V[E[k][0]][n.index(metric.mentions(E[k][1]["word"])[0])] for k in both]); R["COCO objects without people"] = dict(claims=len(both), wrong=int(y[both].sum()), version_1=round(auc(s, y[both]), 3), v2=round(auc(S["v2"][both], y[both]), 3)); print(R["COCO objects without people"])
    import eye_system as Y
    import lcr_rows
    k, T_, old = Y.C.words, {}, config.ROOT / "output/reh_exam/explore/combined/out"; Y.P = config.ROOT / "output/reh_exam/data/cache/pipeline"
    for s in STEMS:
        Y.OUT = old; today = lcr_rows.rows(s)["no_action"]; Y.OUT = C.STORE / "out_fliceye_v2"
        if (Y.OUT / f"sys_{s}.json").exists():
            D_ = cache.load_json(Y.OUT / f"sys_{s}.json")["doubted"]; raw = {x["id"]: x["draft"] for x in cache.load_json(Y.P / f"A_{s}_lcr4.json")}; new = Y.captions(s)["system"]; T_ |= {f"{s}|{i}": dict(B0=k(raw[i]), rerank=k(today[i]), LCR=k(new[i])) for i in raw if k(new[i]) != k(raw[i]) and i in D_}; R[s] = dict(doubted=len(D_), changed=sum(i in D_ and k(new[i]) != k(raw[i]) for i in raw)); print(s, R[s])
    if T_:
        cache.save_json(T_, N.HERE / "out/final_texts_flickr_check.json"); print(len(T_), "captions for the judge")
    cache.save_json(R, N.HERE / "out/fliceye.json")


def judge(most=200):
    """Sheets of exam 2 for astra_judge.sh: draft (B0), today's object step with the COCO eye (rerank), this eye (LCR); at most 200 pictures, drawn at random."""
    import judge_distinct as J
    import named
    named.fetch = lambda ids: None; T_ = cache.load_json(N.HERE / "out/final_texts_flickr_check.json"); keys = sorted(T_); keep = [keys[k] for k in np.random.default_rng(415).permutation(len(keys))[:most]]; p = N.HERE / "out/judged_texts.json"; cache.save_json({k: T_[k] for k in keep}, p); J.make("final_flickr_check", str(p), "B0", "rerank", "LCR")


if __name__ == "__main__":
    coco.register(); cmd, arm = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "v2"; C.STORE.mkdir(parents=True, exist_ok=True)
    if cmd in ("train", "apply"):
        install(arm); T.train(EPOCHS, BS, WORKERS, LR) if cmd == "train" else T.apply(("B", "validation"), 2 * BS, WORKERS)
    else:
        dict(system=lambda: system(arm), score=score, judge=judge)[cmd]()
