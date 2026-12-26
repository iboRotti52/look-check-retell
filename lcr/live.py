"""One arbitrary image through the evaluated system: draft -> Look -> Check S4 -> Retell -> re-check.

There is no second implementation here. `mount` serves freshly computed features of an image file under the ids
live_0000, live_0001, ... through the three functions the pipeline already reads features with (cache.open_blip,
cache.OwlCache, data.load_image); `run_image` then calls the same functions as scripts/53_retell_eval.py. The same
`run_image` also accepts a dataset id and then reads the disk caches, so `compare` can check one against the other
(scripts/54_demo.py verify). A live id has no row in the dataset, so asking for its references is an error.
"""
from __future__ import annotations

import difflib
import hashlib
import io
import re
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from . import cache, claims, config, data, guided, look, pipeline, subtract, trust

SPLIT = "live"
SIGNALS = ("lp", "entropy", "margin", "lp_null", "vis_gain", "rel_pos")


# ---------------------------------------------------------------- one image instead of a split cache
@dataclass
class LiveImage:
    name: str
    image: Image.Image
    sha256: str = ""
    patches: np.ndarray | None = None      # (577, 768) float16, as in data/cache/blip
    prop: dict | None = None               # one entry of data/cache/owl

    @classmethod
    def from_bytes(cls, raw: bytes, name: str) -> "LiveImage":
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
        return cls(name, im, hashlib.sha256(raw).hexdigest())

    @classmethod
    def from_file(cls, path) -> "LiveImage":
        return cls.from_bytes(Path(path).read_bytes(), Path(path).name)

    def detect(self, detector) -> "LiveImage":
        """Class-agnostic OWLv2 proposals; the caption's words are scored against them later, in Check."""
        self.prop = detector.proposals([self.image])[0]
        return self

    def encode(self, cap) -> "LiveImage":
        # float16 like scripts/02_cache_features.py: the evaluated system reads its features at that precision
        self.patches = cap.encode_images([self.image]).float().cpu().numpy().astype(np.float16)[0]
        return self


def live_id(i: int) -> str:
    return data.image_id(SPLIT, i)


@contextmanager
def mount(images: list[LiveImage]):
    """Serve `images` as the split "live". Every other split still reads its own files (the detector cache of a
    split is loaded once per mount instead of once per call)."""
    blip, owl, load = cache.open_blip, cache.OwlCache, data.load_image
    disk_owl = lru_cache(maxsize=None)(owl)

    def load_image(iid):
        split, i = data.parse_id(iid)
        return images[i].image if split == SPLIT else load(iid)

    cache.open_blip = lambda split, mode="r": [x.patches for x in images] if split == SPLIT else blip(split, mode)
    cache.OwlCache = lambda split: [x.prop for x in images] if split == SPLIT else disk_owl(split)
    data.load_image = load_image
    try:
        yield [live_id(i) for i in range(len(images))]
    finally:
        cache.open_blip, cache.OwlCache, data.load_image = blip, owl, load


class LazySam:
    """SAM (person claims only), loaded at the first person claim and then shared by all passes."""

    def __init__(self, dev=None):
        self.dev, self.model = dev, None

    def __call__(self, image, maps):
        if self.model is None:
            from .look_v4 import SamBoxes
            self.model = SamBoxes(self.dev)
        return self.model(image, maps)


# ---------------------------------------------------------------- captioner confidence (inputs of lcr/trust.py)
def average_image(path: Path | None = None) -> np.ndarray:
    """Mean BLIP embedding of half B, the 'average image' of scripts/21_caption_signals.py; computed once."""
    path = path or config.CACHE / "blip" / "mean_B.f32.npy"
    if not path.exists():
        mm = cache.open_blip("train")
        rows = sorted(data.parse_id(i)[1] for i in data.ids("B"))
        acc = np.zeros(mm.shape[1:], np.float64)
        for s in range(0, len(rows), 32):
            acc += np.asarray(mm[rows[s:s + 32]], np.float64).sum(0)
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, (acc / len(rows)).astype(np.float32))
        tmp.rename(path)
    return np.load(path)


@torch.no_grad()
def caption_signals(cap, emb: torch.Tensor, null: torch.Tensor, row: dict) -> dict:
    """{class: signals} for one draft; same quantities as scripts/21_caption_signals.py. emb, null: (577, 768)."""
    ids, mask = cap.encode_captions([row["draft"]])
    ids, mask = ids.to(cap.dev), mask.to(cap.dev)
    step = lambda e: torch.log_softmax(cap.decoder_forward(ids, mask, e[None]).logits.float(), dim=-1)[0]
    with_image, without = step(emb), step(null)
    ws, pos = cap.word_alignment(ids[0].cpu())
    found = {c.cls: pos[c.index] for c in claims.extract_from_words(ws)}
    out = {}
    for c in row["claims"]:
        p = found.get(c["cls"])
        if p is None:
            continue
        if p != c["pos"]:
            raise ValueError(f"claim alignment changed: {c['cls']} at {c['pos']}, re-tokenised {p}")
        tok, lps = int(ids[0, p]), with_image[p - 1]
        lp, lp_null = float(lps[tok]), float(without[p - 1, tok])
        other = lps.clone(); other[tok] = -float("inf")
        out[c["cls"]] = dict(lp=lp, entropy=float(-(lps.exp() * lps).sum()), margin=lp - float(other.max()),
                             lp_null=lp_null, vis_gain=lp - lp_null, rel_pos=p / max(int(mask.sum()) - 1, 1))
    return out


# ---------------------------------------------------------------- the run
def claim_view(c: dict, att=None, signals: dict | None = None, judged: dict | None = None) -> dict:
    """What the trace and the figure show about one claim."""
    r = c["rec_att"]
    tau, best = r.get("tau_claim"), r.get("s_image_veto")
    j = judged or {}
    return dict(word=c["word"], cls=c["cls"], kind=c["kind"], pos=c["pos"], action=r.get("action", "skip"),
                substitute=r.get("substitute", ""), reason=r["reason"], verdict=r["verdict"], box=r["box"],
                box_source=r.get("box_source", "owlv2"), s_claim=r["s_claim"], tau=tau, s_image=best,
                margin=None if tau is None or best is None else best - tau,
                abstain=bool(r.get("abstain_class", False)),
                s_alt=r["s_alt"], alt=r["alt"],
                person_score=r["regions"][0]["raw_claim_score"] if c["kind"] == "person" and r["regions"] else None,
                candidates=[dict(box=t["box"], s_claim=t["s_claim"], weight=t["attention_weight"]) for t in r["regions"]],
                signals=signals, p_supported=j.get("p_supported"),
                arbitrated=j["rec_att"].get("action") if judged else None,
                attention=None if att is None else np.asarray(att, np.float64).round(7).tolist())


def recheck(cap, iid: str, text: str, sam=None) -> tuple[bool, list[dict]]:
    """Look + Check on a finished caption, and guided.accept's answer."""
    row, _ = next(iter(pipeline.run_lcr(cap, [iid], bs=1, sam=sam, texts_by_id={iid: text})))
    return guided.accept(row), [claim_view(c) for c in row["claims"]]


def same_words(a: str, b: str) -> bool:
    return claims.words(a) == claims.words(b)


def guided_system(cap, iid: str, emb, view: dict, sam=None, memo: dict | None = None) -> dict:
    """LCR-G on one row as in scripts/53 (`guided`): plan, regenerate, re-check, accept or keep the draft.
    LCR-A is the same call on the arbitrated row."""
    draft, plan = view["draft"], guided.plan(view)
    if plan is None:
        return dict(status="no_contradiction", plan=None, proposal=None, recheck=None, final=draft)
    memo = {} if memo is None else memo
    key = (plan["prefix"], tuple(plan["banned"]))
    if key not in memo:
        text = guided.regenerate(cap, emb, plan)
        memo[key] = (text, *recheck(cap, iid, text, sam))
    text, ok, checked = memo[key]
    status = "rejected" if not ok else "same_words" if same_words(text, draft) else "changed"
    return dict(status=status, plan=plan, proposal=text, recheck=checked, final=text if ok else draft)


def subtract_system(cap, emb, row: dict, signals: dict, models: dict, gate: str = "S-s4") -> dict:
    """LCR-S on one row as in scripts/57: take the distrusted phrases out, or keep the draft. No word is written and
    there is no re-check, because no new object can enter the caption."""
    bad = subtract.flagged(row, signals, {}, models, gate)
    if not bad:
        return dict(status="no_contradiction", plan=None, proposal=None, recheck=None, final=row["draft"], flagged=[])
    final = subtract.edit(row, bad, lambda texts: subtract.fluency(cap, emb, texts))
    return dict(status="no_safe_cut" if same_words(final, row["draft"]) else "changed", plan=None, proposal=None, recheck=None,
                final=final, flagged=[c["word"] for c in bad])


class Trained:
    """A trained pathway run through scripts/06_train_retell.py's own `evaluate` (as scripts/53 `trained` does).
    Its evidence is removed after every caption, so later drafts and checks use the plain frozen captioner."""

    def __init__(self, name: str, pathway, trainer: dict, queries):
        self.name, self.pathway, self.trainer, self.queries = name, pathway, trainer, queries

    def __call__(self, cap, iid: str, row: dict, sam=None) -> dict:
        bank = self.trainer["Bank"]([row], self.queries)
        try:
            gens, _ = self.trainer["evaluate"](cap, self.pathway, bank, [iid], self.name.split("_")[0],
                                               pipeline.thresholds(), {}, condition="real")
        finally:
            self.pathway.set_evidence(None)
        text = gens[iid]
        ok, checked = recheck(cap, iid, text, sam)
        return dict(status="same_words" if same_words(text, row["draft"]) else "changed", plan=None, proposal=text,
                    recheck=checked, recheck_clean=ok, final=text,
                    note="no acceptance step: the output is final, the re-check is shown for information")


def run_image(cap, iid: str, *, null, trust_model: dict, sam=None, trained: Trained | None = None,
              step=lambda name, trace: None) -> dict:
    """Trace of one image id (live or dataset). `step(name, trace)` is called as each stage finishes."""
    row, maps = next(iter(pipeline.run(cap, [iid], bs=1, region_rule="lcr", sam=sam)))
    if row["bundle_id"] != trust_model["bundle_id"]:
        raise ValueError("results/retell_trust.json was fitted on records of a different Check bundle")
    split, i = data.parse_id(iid)
    emb = torch.from_numpy(np.array(cache.open_blip(split)[i])).float().to(cap.dev)
    signals = caption_signals(cap, emb, torch.as_tensor(null).to(cap.dev), row)
    judged = trust.arbitrate(row, signals, trust_model)
    trace = dict(id=iid, draft=row["draft"], bundle_id=row["bundle_id"],
                 claims=[claim_view(c, m, signals.get(c["cls"]), j)
                         for c, m, j in zip(row["claims"], maps, judged["claims"], strict=True)], systems={})
    for name in ("draft", "look", "check"):
        step(name, trace)
    memo: dict = {}
    for name, view in (("LCR-G", row), ("LCR-A", judged)):
        trace["systems"][name] = guided_system(cap, iid, emb, view, sam, memo)
        step(name, trace)
    trace["systems"]["LCR-S"] = subtract_system(cap, emb, row, signals, dict(arbiter=trust_model))
    step("LCR-S", trace)
    if trained is not None:
        trace["systems"][trained.name] = trained(cap, iid, row, sam)
        step(trained.name, trace)
    return trace


# ---------------------------------------------------------------- live path == evaluated path?
def compare(a: dict, b: dict, *, score_tol: float, min_iou: float) -> dict:
    """Differences between two traces of the same image. Text and decisions must be identical; scores and boxes
    may drift within the given tolerances. Fields one side does not have (stored records) are not compared."""
    bad, drift, iou, tv = [], 0.0, 1.0, 0.0
    if a["draft"] != b["draft"]:
        bad.append(f"draft: {a['draft']!r} != {b['draft']!r}")
    elif [c["cls"] for c in a["claims"]] != [c["cls"] for c in b["claims"]]:
        bad.append("different claims")
    else:
        for x, y in zip(a["claims"], b["claims"]):
            for f in ("word", "pos", "action", "substitute", "arbitrated"):
                if None not in (x[f], y[f]) and x[f] != y[f]:
                    bad.append(f"{x['word']}.{f}: {x[f]!r} != {y[f]!r}")
            pairs = [(x[f], y[f]) for f in ("s_claim", "s_image", "person_score")]
            pairs += [(x["signals"][s], y["signals"][s]) for s in SIGNALS] if x["signals"] and y["signals"] else []
            for p, q in pairs:
                if p is not None and q is not None:
                    drift = max(drift, abs(p - q))
            if bool(x["box"]) != bool(y["box"]):
                bad.append(f"{x['word']}: region on one side only")
            elif x["box"]:
                iou = min(iou, float(look.iou(np.array(x["box"]), np.array([y["box"]]))[0]))
            if x["attention"] and y["attention"]:
                tv = max(tv, 0.5 * float(np.abs(np.subtract(x["attention"], y["attention"])).sum()))
    for name in a["systems"].keys() & b["systems"].keys():
        if a["systems"][name]["final"] != b["systems"][name]["final"]:
            bad.append(f"{name}: {a['systems'][name]['final']!r} != {b['systems'][name]['final']!r}")
    if drift > score_tol:
        bad.append(f"score drift {drift:.4g} > {score_tol}")
    if iou < min_iou:
        bad.append(f"box IoU {iou:.3f} < {min_iou}")
    return dict(ok=not bad, differences=bad, max_score_drift=drift, min_box_iou=iou, max_attention_tv=tv)


# ---------------------------------------------------------------- choosing examples, showing changes
def outcome(row: dict, text: str, present: set[str]) -> str:
    """Automatic reference proxy (a class some reference mentions), not a human judgement."""
    if same_words(row["draft"], text):
        return "unchanged"
    _, _, repaired, _, lost = guided.trace(row, text, present)
    return "mixed" if repaired and lost else "repair" if repaired else "loss" if lost else "neutral"


def _key(word: str) -> str:
    return re.sub(r"[^a-z0-9]", "", word.lower())


def word_changes(draft: str, final: str) -> tuple[list[tuple[str, bool]], list[tuple[str, bool]]]:
    """(draft words, final words), each word with True if it is not shared with the other caption."""
    a, b = draft.split(), final.split()
    ka, kb = [True] * len(a), [True] * len(b)
    for m in difflib.SequenceMatcher(None, [_key(w) for w in a], [_key(w) for w in b], autojunk=False).get_matching_blocks():
        ka[m.a:m.a + m.size] = [False] * m.size
        kb[m.b:m.b + m.size] = [False] * m.size
    return list(zip(a, ka)), list(zip(b, kb))
