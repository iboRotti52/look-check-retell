"""Words that are not words (protocol, "Kelime olmayan kelimeler"): the captioner breaks off rare words of several pieces ("giraf"); it is made to go on from there with real words only.

    python explore/learned/spelling.py lexicon ~/Downloads/lexicon_train2014.json      # -> lexicon.json: words of the human training captions
    python explore/learned/spelling.py write fit                                       # small -> explore/combined/out/spelling_<split>.json for drafts and final captions of beam
    python explore/learned/spelling.py score fit                                       # CPU
"""
import collections
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent / "zoom"), str(HERE.parent / "combined"), str(HERE.parents[1]), str(HERE.parents[1] / "scripts")]
from lcr import cache, chair, claims, coco, config, data  # noqa: E402

letters = lambda t: re.findall(r"[a-z]+", t.lower())


def lexicon():
    return frozenset(cache.load_json(HERE / "lexicon.json"))


def build(path):
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); flickr = collections.Counter(w for h in ("A", "B") for i in data.ids(h) for c in data.references(i) for w in set(letters(c))); words = set(cache.load_json(Path(path).expanduser())) | {w for w, n in flickr.items() if n >= 2} | {w for w in metric.vocab if w.isalpha()} | {"tshirt"}; cache.save_json(sorted(words), HERE / "lexicon.json"); print(len(words), "words")


def broken(text, words):
    """Position in letters(text) of the first word that is none (neither in the captions nor in WordNet) or that only repeats the one before it; else None."""
    from nltk.corpus import wordnet
    ws = letters(text); return next((k for k, w in enumerate(ws) if len(w) > 2 and (w not in words and not wordnet.synsets(w) or k and w == ws[k - 1])), None)


class Speller:
    """Beam search in which every word must be one of `words`."""
    def __init__(self, cap, words):
        self.cap, self.words, tok = cap, words, cap.tok; self.trie = {}
        for w in words:
            node = self.trie
            for p in tok(w, add_special_tokens=False)["input_ids"]:
                node = node.setdefault(p, {})
            node[None] = True
        mark = [i for i in range(len(tok)) if (s := tok.convert_ids_to_tokens(i)) in {".", ",", "-", "'"}]; self.piece = {i for i in range(len(tok)) if tok.convert_ids_to_tokens(i).startswith("##")}; self.start = [k for k in self.trie if k is not None and k not in self.piece]; self.free = self.start + mark + [cap.sep]

    def allowed(self, _, ids):
        ids, node, k = ids.tolist(), self.trie, len(ids) - 1
        if len(ids) == self.locked:
            return [p for p in self.free if p != self.not_again]          # not the same broken word again
        while k > 0 and ids[k] in self.piece:
            k -= 1
        for p in ids[k:]:
            if p not in node:
                return self.free                                          # punctuation, the start token or a locked word
            node = node[p]
        return [p for p in node if p is not None] + (self.free if None in node else [])

    def repair(self, emb, text, tries=4):
        """go_on() until every word is one; a caption that keeps repeating itself is cut where it starts to."""
        for _ in range(tries):
            k = broken(text, self.words)
            if k is None:
                return text
            text = self.go_on(emb, text)
        k = broken(text, self.words); return text if k is None else text[:[m.start() for m in re.finditer(r"[a-z]+", text.lower())][k]].strip(" ,")

    def go_on(self, emb, text):
        """The caption with everything before its first broken word kept."""
        import torch
        k = broken(text, self.words)
        if k is None:
            return text
        w = letters(text)[k]; at = [m.start() for m in re.finditer(r"[a-z]+", text.lower())][k]; head = claims.hyphen(text[:at]); start = torch.tensor([[self.cap.bos, *self.cap.tok(head, add_special_tokens=False)["input_ids"]]], device=emb.device); self.locked, self.not_again = start.shape[1], self.cap.tok(w, add_special_tokens=False)["input_ids"][0] if k and w == letters(text)[k - 1] else None
        out = self.cap.model.text_decoder.generate(input_ids=start, attention_mask=torch.ones_like(start), eos_token_id=self.cap.sep, pad_token_id=self.cap.pad, encoder_hidden_states=emb, encoder_attention_mask=torch.ones(emb.shape[:2], dtype=torch.long, device=emb.device), prefix_allowed_tokens_fn=self.allowed, **{**config.GEN_KWARGS, "min_new_tokens": 1}); return self.cap.decode(out)[0]


def write(split):
    import torch
    import eye_law as L
    import named
    from lcr.captioner import Captioner
    from zoom import encode
    metric, words = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"), lexicon(); config.require_frozen(*L.SHARDS[split]); drafts, _, new, *_ = L.load(split, "beam", metric); todo = {(i, a): t for a, C in (("draft", drafts), ("final", drafts | new)) for i, t in C.items() if broken(t, words) is not None}; print(len(todo), "captions", flush=True); named.fetch({i for i, _ in todo}); S = Speller(Captioner(decoder_weights=str(config.CACHE / "ckpt/decoder_A.pt")), words); out = {}
    with torch.no_grad():
        for n, ((i, a), t) in enumerate(sorted(todo.items())):
            out[f"{a}|{i}"] = dict(old=t, new=S.repair(encode(S.cap, [data.load_image(i)]).float(), t))
            if n % 40 == 0:
                print(n, "/", len(todo), flush=True)
    cache.save_json(out, L.OUT / f"spelling_{split}.json"); print("done")


def score(split):
    import eye_law as L
    metric, words, ev = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"), lexicon(), L.ev(); drafts, J, new, word, truth = L.load(split, "beam", metric); final = drafts | new; T = cache.load_json(L.OUT / f"spelling_{split}.json"); fix = lambda a, C: C | {k.split("|")[1]: L.C.words(v["new"]) for k, v in T.items() if k.startswith(a)}; man = {i: coco.row(i) for i in drafts}; caps = {"draft": drafts, "draft + spelling": fix("draft", drafts), "system": final, "system + spelling": fix("final", final)}; U = {}
    for n, c in caps.items():
        m = ev(c, drafts, man, metric); U[n] = L.C.utility(m); s = m.sum(0); print(n, dict(U=round(float(U[n].mean()), 2), broken=sum(broken(t, words) is not None for t in c.values()), CHAIR_i=round(float(100 * s[2] / s[1]), 2), recall=round(float(100 * s[5] / s[4]), 2), CIDEr=round(float(m[:, 0].mean()), 4)))
    d = U["system + spelling"] - U["system"]; print("gain in U", round(float(d.mean()), 2), np.quantile(d[np.random.default_rng(415).integers(0, len(d), (3000, len(d)))].mean(1), [.025, .975]).round(2));
    for k, v in [x for x in T.items() if x[0].startswith("final")][:30]:
        print("  ", v["old"], "=>", v["new"])


if __name__ == "__main__":
    coco.register(); build(sys.argv[2]) if sys.argv[1] == "lexicon" else dict(write=write, score=score)[sys.argv[1]](sys.argv[2])
