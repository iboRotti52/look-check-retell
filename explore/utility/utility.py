"""Yön U: the caption with the largest expected number of correct objects (PLAN.md). Numpy and text only; no model is loaded here.

    V(y) = sum over named objects of (1 + L) P - L        (correct +1, wrong -L, silence 0; L = 1 is the project's U)
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import nltk
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "evidence"), str(HERE.parents[1])]
import human_gate as hg  # noqa: E402  (Route 2: signals and COCO label of a drafted word)
from lcr import claims, config, guided, subtract, trust  # noqa: E402
from lcr.region_evidence import CONFUSION_CLEAN, GROUP, proposal_logits, set_matrix  # noqa: E402
from lcr.vocab import CLASS_INDEX, CLASSES, KIND, SURFACE_TO_CLASS, THINGS  # noqa: E402

# arm: (signals, where the substitute is looked for)
ARMS = {"U-full": ("both", "look"), "U-cut": ("both", None), "U-img": ("both", "image"), "U-det": ("det", "look"), "U-cap": ("cap", "sampled")}
COLS = dict(both=[0, 1], det=[0], cap=[1])
RIVAL = set_matrix(CONFUSION_CLEAN)
PLURAL_ONLY = {"glasses", "goggles", "pants", "shorts", "stairs"}
PLURAL = dict(sheep="sheep", fish="fish", bus="buses", scarf="scarves", leaf="leaves")


# ------------------------------------------------------------------------------------------------ detector, every class
class Scorer:
    """S4's rival-aware margin X_j - tau_j of every class: in the whole image and in each claim's Look regions."""

    def __init__(self, bundle: dict, queries: np.ndarray):
        self.q, self.mu, self.sd = np.asarray(queries, np.float32), np.asarray(bundle["mu"]), np.asarray(bundle["sd"])
        self.tau = np.array([np.nan if t is None else t for t in bundle["tau"]], float)
        self.weight, M = bundle["rival_weight"], set_matrix(bundle["confusion"])
        self.rivals = [(j, np.where(M[j])[0]) for j in range(len(CLASSES)) if M[j].any()]

    def __call__(self, prop: dict, regions: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
        lg = (proposal_logits(prop, self.q) - self.mu) / self.sd
        v = lg.copy()
        for j, r in self.rivals:
            v[:, j] -= self.weight * np.maximum(lg[:, r].max(1) - lg[:, j], 0)
        none = np.full(len(CLASSES), -np.inf)
        return (v.max(0) if len(v) else none) - self.tau, np.array([(v[r].max(0) if r else none) - self.tau for r in regions]).reshape(-1, len(CLASSES))


# ------------------------------------------------------------------------------------------------------------- slots
class Judge:
    """What the labels can see. COCO: CHAIR's objects. Flickr8k: vocabulary classes, judged by the references (automatic proxy)."""

    def __init__(self, metric=None):
        self.metric, self.seen = metric, {}
        self.word = {j: j if metric is None else None if j == "glasses" else next(iter(metric.mentions(j)), None) for j in THINGS}

    def objects(self, text):
        if text not in self.seen:
            self.seen[text] = {c.cls for c in claims.extract(text)} if self.metric is None else set(self.metric.mentions(text))
        return self.seen[text]

    def claim(self, draft, c):
        return c["cls"] if self.metric is None else hg.coco_object(draft, c, self.metric)


@dataclass
class Slot:
    row: int                     # index of the image
    claim: dict
    x: list                      # [detector margin in the image, sample share]
    obj: str | None              # object the labels count, None if they cannot judge the word
    s4: bool
    cand: dict = field(default_factory=dict)      # proposer -> (names, features (n, 2))


def slots(rows, sigs, shares, X, R, judge) -> list[Slot]:
    """One Slot per claim LCR-S may touch. X[i]: class margins of image i; R[i][k]: of claim k's Look regions."""
    out = []
    for i, r in enumerate(rows):
        share, named = shares[r["id"]], {c["cls"] for c in r["claims"]}
        said = judge.objects(r["draft"])
        for k, c in enumerate(r["claims"]):
            v = hg.values(c, sigs[r["id"]], share)
            if v is None:
                continue
            s = Slot(i, c, [v["margin"], v["share"]], judge.claim(r["draft"], c), c["rec_att"]["action"] in ("replace", "remove"))
            ok = [j for j in THINGS if RIVAL[CLASS_INDEX[c["cls"]], CLASS_INDEX[j]] and j not in named and np.isfinite(X[i][CLASS_INDEX[j]])
                  and (judge.word[j] not in said if judge.word[j] else s.obj is None)]
            ix, sh = [CLASS_INDEX[j] for j in ok], np.array([share.get(j, 0.) for j in ok])
            for where, m in (("look", R[i][k][ix]), ("image", X[i][ix])):
                s.cand[where] = (ok, np.c_[m, sh]) if np.isfinite(m).all() else ([], np.zeros((0, 2)))
            seen = np.where(sh > 0)[0]
            s.cand["sampled"] = ([ok[j] for j in seen], np.c_[X[i][ix], sh][seen])
            out.append(s)
    return out


# ------------------------------------------------------------------------------------------------------ probability
def logit(model, x):
    x = np.asarray(x, float).reshape(-1, len(model["mu"]))
    return model["w"][0] + (x - model["mu"]) / np.asarray(model["sd"]) @ np.asarray(model["w"][1:])


sigmoid = lambda z: 1 / (1 + np.exp(-np.clip(np.asarray(z, float), -500, 500)))


def fit(x, y, names):
    x, y = np.asarray(x, float), np.asarray(y, bool)
    if y.all() or not y.any() or not np.isfinite(x).all():
        raise ValueError(f"cannot fit {names}: {int(y.sum())} right of {len(y)}, finite {np.isfinite(x).all()}")
    return dict(trust.fit(x, y), features=names)


def best(model, slot, where):
    """The slot's most probable substitute under step 1: (name, logit), or None."""
    names, x = slot.cand[where]
    if not names:
        return None
    z = logit(model["pick"], x[:, model["cols"]]); j = int(z.argmax())
    return names[j], float(z[j])


def fit_arm(ss, right, arm, judge, min_right=30):
    """right(row index, object) -> bool. Slots the labels cannot judge are not used."""
    signals, where = ARMS[arm]; cols = COLS[signals]; names = [("margin", "share")[c] for c in cols]
    ss = [s for s in ss if s.obj is not None]
    m = dict(arm=arm, signals=signals, where=where, cols=cols, claim=fit([[s.x[c] for c in cols] for s in ss], [right(s.row, s.obj) for s in ss], names))
    if where is None:
        return m
    pairs = [(x, right(s.row, judge.word[j])) for s in ss for j, x in zip(*s.cand[where]) if judge.word[j]]
    if sum(y for _, y in pairs) < min_right or all(y for _, y in pairs):
        return dict(m, where=None, note="too few right substitutes")
    m["pick"] = fit([x[cols] for x, _ in pairs], [y for _, y in pairs], names)
    top = [(best(m, s, where), s) for s in ss]
    top = [([b[1], float(logit(m["claim"], [s.x[c] for c in cols])[0])], right(s.row, judge.word[b[0]])) for b, s in top if b and judge.word[b[0]]]
    if sum(y for _, y in top) < min_right or all(y for _, y in top):
        return dict(m, where=None, note="too few right picked substitutes")
    return dict(m, substitute=fit([x for x, _ in top], [y for _, y in top], ["logit_pick", "logit_claim"]))


def probabilities(model, slot):
    """P_c, and (j, P_j) or None. A word the labels cannot judge is kept (P = 1) unless S4 contradicts it."""
    z = float(logit(model["claim"], [slot.x[c] for c in model["cols"]])[0])
    b = best(model, slot, model["where"]) if model["where"] else None
    sub = (b[0], float(sigmoid(logit(model["substitute"], [b[1], z]))[0])) if b else None
    return (float(sigmoid(z)) if slot.obj is not None or slot.s4 else 1.), sub


# ----------------------------------------------------------------------------------------------------------- wording
def swap(text: str, cls: str, new: str) -> str | None:
    """`new` written over the only word of class `cls`, in its number and with the right article; None where that is unsafe."""
    ws = claims.words(text); tags = [t for _, t in nltk.pos_tag(ws)]
    at = [i for i, w in enumerate(ws) if claims.word_class(w) == cls]
    if len(at) != 1:
        return None
    i, old = at[0], ws[at[0]]
    if i + 1 < len(ws) and tags[i + 1] in ("NN", "NNS") or i and tags[i - 1] in ("NN", "NNS") and ws[i - 1] not in subtract.CARRY | subtract.DET | subtract.PREP:
        return None                                                       # 'tennis racket', 'dog house'
    if (cls in PLURAL_ONLY) != (new in PLURAL_ONLY) or ws[max(i - 2, 0):i] == ["pair", "of"] and new not in PLURAL_ONLY:
        return None                                                       # 'a pants', 'a pair of hat'
    many = new not in PLURAL_ONLY and (old not in SURFACE_TO_CLASS and old.endswith("s") or old in ("puppies", "leaves", "cattle"))
    word = PLURAL.get(new) or guided.substitute_word("things", new) if many else new
    left = guided.article(ws[:i], word)
    if left[-1:] == ["an"] and word.startswith("uni"):
        left = [*left[:-1], "a"]
    out = [*left, word, *ws[i + 1:]]
    want = {c.cls for c in claims.extract_from_words(ws)} - {cls} | {new}
    return " ".join(out) if {c.cls for c in claims.extract_from_words(out)} == want else None


def reads(old: str, new: str) -> bool:
    """False if a cut took the sentence's verb, put a preposition before a participle, or left a bare singular noun behind it."""
    a, b = (nltk.pos_tag(claims.words(t)) for t in (old, new))
    if any(t[:2] == "VB" for _, t in a) and not any(t[:2] == "VB" for _, t in b):
        return False
    before = {(x[0], y[0]) for x, y in zip(a, a[1:])}
    for i, ((w, _), (v, t)) in enumerate(zip(b, b[1:])):
        if (w, v) in before or w not in subtract.PREP | subtract.CARRY:
            continue
        rest = [x for _, x in b[i + 1:]]
        while rest and rest[0] == "JJ":
            rest.pop(0)
        if t == "VBG" and w in subtract.PREP or rest and rest[0] == "NN" and (len(rest) == 1 or rest[1] not in ("NN", "NNS")):
            return False
    return True


# ---------------------------------------------------------------------------------------------------------- decision
NO_MODEL = lambda texts: np.zeros(len(texts))                             # wording check off (no captioner on this machine)


def value(p, L=1.):
    return (1 + L) * p - L


names = lru_cache(100_000)(lambda text: frozenset(c.cls for c in claims.extract(text)))


@lru_cache(100_000)
def _operate_no_model(text, cls, sub):
    return _operate(text, cls, sub, NO_MODEL)


def operate(text, cls, sub, score):
    """The two edits of one word: {'cut': caption, 'swap': caption}, only those that can be worded."""
    return _operate_no_model(text, cls, sub) if score is NO_MODEL else _operate(text, cls, sub, score)


def _operate(text, cls, sub, score):
    out, cut = {}, subtract.subtract(text, cls, score)
    if sub is not None and sub not in names(text):
        new = swap(text, cls, sub)
        if new is not None:
            lp = score([new, " ".join(claims.words(text))])
            if lp[0] >= lp[1] - subtract.MAX_DROP:
                out["swap"] = new
    if cut != text and reads(text, cut):
        out["cut"] = cut
    return out


def decide(draft: str, words: list[tuple[str, float, tuple | None]], score=NO_MODEL, L=1.):
    """words: (class, P_c, (j, P_j) or None) in caption order. -> caption, [(op, class, substitute, gain)].
    A lost word without a P (person, scenery) counts as correct."""
    text, log, open_, p = draft, [], list(words), {c: q for c, q, _ in words}
    while True:
        found, options = names(text), []
        for w in open_:
            c, pc, sub = w
            top = 0. if sub is None else max(value(sub[1], L), 0.)
            if c not in found or top - value(pc, L) <= 0:                 # nothing reachable can beat keeping
                continue
            for op, new in operate(text, c, sub and sub[0], score).items():
                lost = found - names(new)
                gain = (value(sub[1], L) if op == "swap" else 0.) - sum(value(p.get(x, 1.), L) for x in lost)
                options.append((gain, op, w, new))
        gain, op, w, new = max(options, key=lambda o: o[0], default=(0., None, None, None))
        if gain <= 1e-12:
            return text, log
        text = new; open_.remove(w); log.append((op, w[0], w[2][0] if op == "swap" else None, gain))


def run(rows, ss, prob, scorer=lambda iid: NO_MODEL, L=1.):
    """prob(slot) -> (P_c, substitute). Returns captions and edit logs by image id."""
    by = {}
    for s in ss:
        by.setdefault(s.row, []).append((s.claim["cls"], *prob(s)))
    made = {r["id"]: decide(r["draft"], by.get(i, []), scorer(r["id"]), L) for i, r in enumerate(rows)}
    return {i: t for i, (t, _) in made.items()}, {i: g for i, (_, g) in made.items()}


def random_twin(rows, ss, prob, logs, scorer=lambda iid: NO_MODEL, seed=config.SEED):
    """For every edited caption, its first operation on a random claim the arm left alone: same group, same judged status, one per image."""
    pool, out = {}, {}
    for k in np.random.default_rng(seed).permutation(len(ss)):
        s = ss[int(k)]
        if s.claim["cls"] not in {g[1] for g in logs[rows[s.row]["id"]]}:
            pool.setdefault((GROUP[s.claim["cls"]], s.obj is None), []).append(s)
    status = {(rows[s.row]["id"], s.claim["cls"]): s.obj is None for s in ss}
    for iid in sorted(i for i, g in logs.items() if g):
        op, cls = logs[iid][0][:2]; queue = pool.get((GROUP[cls], status[iid, cls]), []); skipped = []
        while queue:
            s = queue.pop(); r = rows[s.row]
            if r["id"] in out:
                continue
            sub = prob(s)[1]; new = operate(r["draft"], s.claim["cls"], sub and sub[0], scorer(r["id"])).get(op)
            if new:
                out[r["id"]] = new
                break
            skipped.append(s)                                             # may still suit the other operation
        queue += skipped[::-1]
    return {r["id"]: out.get(r["id"], r["draft"]) for r in rows}


def s4_prob(s: Slot):
    """S4 as a point-mass P: contradicted 0, else 1; its own substitute 1."""
    r = s.claim["rec_att"]
    return float(not s.s4), (r["substitute"], 1.) if r["action"] == "replace" else None


def load(name):
    return json.loads((config.CACHE / "pipeline" / name).read_text())
