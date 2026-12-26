"""Instructions as text, synthetic edit pairs whose target is unpredictable without the instruction, and edit checks.

Prompt: the draft with the instruction written right after the claimed word, in ordinary vocabulary:
    a dog chases a ball ( no , frisbee ) on the grass   -> a dog chases a frisbee on the grass
    a dog in a red collar ( no ) runs                   -> a dog runs
No torch here; everything runs on CPU.
"""
from __future__ import annotations

import difflib
import json
import sys
from collections import Counter
from pathlib import Path

import nltk
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from lcr import claims, corrupt, guided, subtract  # noqa: E402
from lcr.region_evidence import GROUP
from lcr.vocab import KIND  # noqa: E402

REMOVE = ""                       # an edit is (class, substitute); an empty substitute means remove
PREPS = set("in on at with near by over under through along across behind beside against from into onto outside "
            "inside around down up beneath above between during towards toward past off".split())
NP_TAGS = {"DT", "JJ", "JJR", "JJS", "CD", "NN", "NNS", "PRP$", "VBN", "VBG"}
VERBLIKE = {"holding", "carrying", "pulling", "pushing", "throwing", "catching", "chasing"}
COLOURS = set("black white brown red blue green yellow orange pink purple gray grey tan gold silver".split())
GOVERNORS = VERBLIKE | {"wearing", "of", "to"}
DANGLING = PREPS | {"and", "is", "are", "a", "an", "the", "of", "to", "while", "has", "looks", "next", "front"}
KINDS = ("swap", "delete", "insert", "real", "untagged", "ask")
MIX = (0.12, 0.23, 0.20, 0.10, 0.10, 0.25)


def ask(text: str, cls: str) -> str:
    """The question form: the model answers `right` or `wrong` instead of editing."""
    return tag(text, [(cls, "?")]).replace("( no , ? )", "( ? )")


def tag(text: str, edits: list[tuple[str, str]]) -> str:
    """The draft with each instruction after the first mention of its class. No edits: the plain draft."""
    ws, todo, out = claims.words(text), dict(edits), {}
    for c in claims.extract_from_words(ws):
        if c.cls in todo:
            out[c.index] = f"( no , {todo[c.cls]} )" if todo[c.cls] else "( no )"
    return " ".join(w if i not in out else f"{w} {out[i]}" for i, w in enumerate(ws))


def swap(text: str, cls: str, new: str) -> str:
    """Write class `new` over the first mention of `cls` (article and number follow, as in LCR-G)."""
    ws = claims.words(text)
    c = next(c for c in claims.extract_from_words(ws) if c.cls == cls)
    w = guided.substitute_word(c.word, new)
    return " ".join([*guided.article(ws[:c.index], w), w, *ws[c.index + 1:]])


def np_start(ws, tags, i):
    """First word of the noun phrase whose head is word i."""
    j = i
    while j > 0 and ws[j - 1] not in PREPS | GOVERNORS:
        if j > 1 and ws[j - 1] == "and" and ws[j - 2] in COLOURS and (ws[j] in COLOURS or tags[j] == "JJ"):
            j -= 2                                       # a black and white checkered shirt
        elif tags[j - 1] in NP_TAGS and (not ws[j - 1].endswith("ing") or (j > 1 and tags[j - 2] == "DT")):
            j -= 1                                       # a swimming cap, but not `is riding horses`
        else:
            break
    return j


def remove_class(text: str, cls: str) -> str | None:
    """Take `cls` out of the caption: drop its phrase if that leaves a sentence, else use a generic noun
    (`catches a toy` -> `catches something`, `a horse stands` -> `an animal stands`). None if neither is safe."""
    ws = claims.words(text)
    c = next((c for c in claims.extract_from_words(ws) if c.cls == cls), None)
    if c is None:
        return None
    tags, i = [t for _, t in nltk.pos_tag(ws)], c.index
    j = np_start(ws, tags, i)
    left, right = ws[:j], ws[i + 1:]
    if right and (tags[i + 1] in ("NN", "NNS") or right[0] in ("of", "or", "that", "which")):
        return None                                      # modifies the next noun, or carries a complement
    if len(right) > 1 and right[0] == "and" and tags[i + 2] in NP_TAGS and left and left[-1] in PREPS | GOVERNORS:
        return " ".join(left + right[1:])                # in a cap and goggles -> in goggles
    if left and left[-1] == "and" and len(left) > 2 and tags[j - 2] in ("NN", "NNS"):
        return " ".join(left[:-1] + right)               # a shirt and a hat -> a shirt
    k = j
    if left[-3:-1] == ["in", "front"] or left[-2:-1] == ["next"]:
        k -= 3 if left[-1] == "of" else 2                # in front of, next to
    elif left and left[-1] in PREPS | GOVERNORS:
        k -= 1
        while k > 0 and ws[k - 1] in PREPS:              # down into
            k -= 1
    if k < j and k >= 2 and ws[k - 1] not in DANGLING and len(right) + k >= 4 and not (right and right[0] == "and"):
        if len(right) > 2 and right[0] in PREPS and right[1] in ("its", "his", "her", "their"):
            right = right[3:]                            # with a stick in its mouth
        elif right[:3] == ["in", "the", "background"]:
            right = right[3:]
        return " ".join(ws[:k] + right)
    if left and left[-1] in PREPS | GOVERNORS and left[-1] not in VERBLIKE:
        return None
    noun = {"animal": "animal", "vehicle": "vehicle"}.get(GROUP[cls])
    if noun is None:
        return None if j < 2 or KIND[cls] == "stuff" else " ".join(left + ["something"] + right)
    head = [w for w, t in zip(ws[j:i], tags[j:i]) if t in ("DT", "CD", "PRP$")]
    plural = c.word.endswith("s") and claims.word_class(c.word[:-1]) == cls
    return " ".join([*guided.article(left + head, noun), noun + "s" * plural, *right])


def described(text: str) -> dict[str, list[str]]:
    """{class: the words that describe it}, articles aside. A cut that glues phrases together changes these:
    `a boy in a blue jacket is holding a soccer ball` -> `a boy in a blue soccer ball`."""
    ws = claims.words(text)
    tags = [t for _, t in nltk.pos_tag(ws)]
    return {c.cls: [w for w in ws[np_start(ws, tags, c.index):c.index] if w not in subtract.DET]
            for c in claims.extract_from_words(ws)}


def violations(draft: str, edits: list[tuple[str, str]], text: str) -> list[str]:
    """What an edited caption did beyond, or short of, its instructions. Empty = the edit contract holds."""
    before, after = {c.cls for c in claims.extract(draft)}, {c.cls for c in claims.extract(text)}
    bad, subs = {c for c, _ in edits}, {s for _, s in edits if s}
    out = [f"kept {c}" for c in sorted(bad & after)] + [f"lost {c}" for c in sorted(before - bad - after)]
    out += [f"added {c}" for c in sorted(after - before - subs)] + [f"missing {c}" for c in sorted(subs - after)]
    old, new = described(draft), described(text)
    out += [f"moved {c}" for c in sorted(before - bad) if c in new and new[c] != old.get(c)]
    ws, n = claims.words(text), len(claims.words(draft))
    return out + ["too short"] * (len(ws) < max(subtract.MIN_WORDS, subtract.MIN_KEPT * n)) + ["dangling"] * bool(ws and ws[-1] in subtract.DANGLING)


def rule_edit(draft: str, edits: list[tuple[str, str]]) -> str | None:
    """Training-free executor: word swap and phrase removal; None if any instruction is out of its reach."""
    text = draft
    for cls, sub in edits:
        if cls not in {c.cls for c in claims.extract(text)}:
            continue
        text = swap(text, cls, sub) if sub else remove_class(text, cls)
        if text is None:
            return None
    return " ".join(claims.words(text))


def phrases(text: str) -> list[tuple[str, str]]:
    """(class, phrase) for every object phrase a human attached: `with a stick`, `wearing a red hat`."""
    ws, out = claims.words(text), []
    tags = [t for _, t in nltk.pos_tag(ws)]
    for c in claims.extract_from_words(ws):
        j = np_start(ws, tags, c.index)
        if c.kind == "thing" and j > 0 and ws[j - 1] in (PREPS | GOVERNORS) - {"of", "to"} and \
                not (c.index + 1 < len(ws) and (tags[c.index + 1] in ("NN", "NNS") or ws[c.index + 1] == "of")):
            p = " ".join(ws[j - 1:c.index + 1])
            if {x.cls for x in claims.extract(p)} == {c.cls}:
                out.append((c.cls, p))
    return out


class Sampler:
    """Draws (image id, prompt, target, kind) from B_fit references and drafts only."""

    def __init__(self, rows, refs, table, seed):
        self.rows, self.refs, self.table = rows, refs, table
        self.present = {r["id"]: claims.reference_classes(refs[r["id"]]) for r in rows}
        self.rng = np.random.default_rng(seed)
        self.real = [r for r in rows if self._real(r)]
        self.pool = [p for r in rows for y in refs[r["id"]] for p in phrases(y)]
        self.count = {r["id"]: Counter(c for y in refs[r["id"]] for c in claims.reference_classes([y])) for r in rows}
        self.right, self.wrong = [], []                 # drafted things: named by >= 2 references / by none
        for r in rows:
            seen = {c.cls for c in claims.extract(r["draft"])}
            for c in r["claims"]:
                if c["kind"] == "thing" and c["cls"] in seen:
                    n = self.count[r["id"]][c["cls"]]
                    (self.right if n >= 2 else self.wrong if n == 0 else []).append((r, c))

    def _real(self, r):
        """A frozen-captioner draft with its reference-unsupported claims tagged; target by rule, contract checked."""
        seen = {c.cls for c in claims.extract(r["draft"])}      # an instruction needs a word to attach to
        wrong = [(c["cls"], REMOVE) for c in r["claims"]
                 if c["kind"] != "person" and c["cls"] in seen - self.present[r["id"]]]
        tgt = rule_edit(r["draft"], wrong) if wrong else None
        return (tag(r["draft"], wrong), tgt) if tgt and not violations(r["draft"], wrong, tgt) else None

    def _reference(self, r):
        return " ".join(claims.words(self.refs[r["id"]][self.rng.integers(len(self.refs[r["id"]]))]))

    def _insert(self, r):
        """A foreign object phrase put into an untouched human caption: the target is exactly what a person wrote."""
        y = self._reference(r)
        ws, (cls, phrase) = y.split(), self.pool[self.rng.integers(len(self.pool))]
        at = [c.index + 1 for c in claims.extract_from_words(ws)
              if c.index + 1 == len(ws) or ws[c.index + 1] in PREPS | {"is", "are"}]
        if not at or cls in self.present[r["id"]]:
            return None
        k = int(self.rng.choice(at))
        x = " ".join(ws[:k] + [phrase] + ws[k:])
        p = tag(x, [(cls, REMOVE)])
        return (r["id"], p, y) if p != x and not violations(x, [(cls, REMOVE)], y) else None

    def _ask(self):
        """Is this word right in this slot? Half right, half wrong, and both text sources on both sides."""
        wrong, human = self.rng.random() < .5, self.rng.random() < .5
        if human:
            r = self.rows[self.rng.integers(len(self.rows))]
            x = self._reference(r)
            cl = [c.cls for c in claims.extract(x) if c.kind == "thing"]
            if not cl:
                return None
            cls = str(self.rng.choice(cl))
            new = corrupt.corrupt_label(cls, self.present[r["id"]], self.table, self.rng) if wrong else None
        else:
            swap_in = wrong and self.rng.random() < .5
            src = self.wrong if wrong and not swap_in else self.right
            if not src:
                return None
            r, c = src[self.rng.integers(len(src))]
            x, cls = " ".join(claims.words(r["draft"])), c["cls"]
            alts = [a for a in c["blip_alts"] if KIND[a] == "thing" and a not in self.present[r["id"]]]
            new = alts[0] if swap_in and alts else None   # what the captioner itself would have said next
            if swap_in and new is None:
                return None
        if wrong and human and new is None:
            return None
        if new:
            x, cls = swap(x, cls, new), new
        p = ask(x, cls)
        return (r["id"], p, "wrong" if wrong else "right") if p != x else None

    def draw(self):
        """One example. Swaps and deletions start from a human caption, so the text around the edit is always right."""
        kind = str(self.rng.choice(KINDS, p=MIX))
        while True:
            if kind == "ask":
                got = self._ask()
                if got:
                    return *got, kind
                continue
            if kind == "real" and self.real:
                r = self.real[self.rng.integers(len(self.real))]
                p, t = self._real(r)
                return r["id"], p, t, kind
            r = self.rows[self.rng.integers(len(self.rows))]
            if kind == "insert":
                got = self._insert(r)
                if got:
                    return *got, kind
                continue
            y = self._reference(r)
            cl = [c.cls for c in claims.extract(y) if c.kind != "person"]
            if not cl:
                continue
            cls = str(self.rng.choice(cl))
            if kind == "delete":
                t = remove_class(y, cls)
                if t and not violations(y, [(cls, REMOVE)], t):
                    return r["id"], tag(y, [(cls, REMOVE)]), t, kind
                continue
            wrong = corrupt.corrupt_label(cls, self.present[r["id"]], self.table, self.rng)
            if wrong is None:
                continue
            x = swap(y, cls, wrong)
            if wrong not in {c.cls for c in claims.extract(x)}:
                continue
            if kind == "untagged":                   # no instruction, no edit, even when the word is wrong
                x = x if self.rng.random() < .5 else y
                return r["id"], x, x, kind
            # target from the prompt text, so the pair differs by the instructed word only
            t = swap(x, wrong, cls)
            if not violations(x, [(wrong, cls)], t):
                return r["id"], tag(x, [(wrong, cls)]), t, "swap"


def edit_weights(source: list[int], target: list[int], w: float) -> np.ndarray:
    """Weight w on the target tokens where copying the draft would be wrong (including the first token after a
    deletion), 1 elsewhere. Without this the few decisive tokens drown in copied ones."""
    out = np.ones(len(target), np.float32)
    for op, _, _, j1, j2 in difflib.SequenceMatcher(None, source, target, autojunk=False).get_opcodes():
        if op != "equal":
            out[j1:max(j2, j1 + 1)] = w
    return out


def load_decisions(rows, policy):
    """{id: [(class, substitute)]} for the images with at least one instruction. Substitutes that the draft
    already names are dropped (they would duplicate an object)."""
    dec = json.loads((HERE / "decisions.json").read_text()) if policy != "s4" else {}
    out = {}
    for r in rows:
        names, edits = {c["cls"] for c in r["claims"]}, []
        for c in r["claims"]:
            if c["kind"] == "person":
                continue
            if policy == "s4":
                act, sub = c["rec_att"]["action"] in ("replace", "remove"), c["rec_att"].get("substitute") or ""
            else:
                d = dec.get(r["id"], {}).get(c["cls"])
                act = d is not None and d["p"] < .5 and (policy == "head" or d["detector_absent"])
                sub = d["substitute"] if d else ""
            if act and c["cls"] in {x.cls for x in claims.extract(r["draft"])}:
                sub = "" if sub in names else sub
                names.add(sub); edits.append((c["cls"], sub))
        if edits:
            out[r["id"]] = edits
    return out


def false_edits(edits, scores_absent: list[str], rng) -> list[tuple[str, str]]:
    """Same claims, but every instruction now names a class absent from the image as the substitute."""
    out = []
    for cls, _ in edits:
        c = [a for a in scores_absent if KIND[a] == KIND[cls] and a != cls and a not in {s for _, s in out}]
        out.append((cls, str(rng.choice(c))) if c else (cls, REMOVE))
    return out

