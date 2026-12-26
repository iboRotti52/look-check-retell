"""Test W (PLAN.md): rewrite from before the doubted phrase while the decoder also sees the crop; score candidate captions under each view."""
import json
import sys

import nltk

from zoom import OUT, P, boxes, cache, claims, config, crop, data, encode, np, square, subtract, torch
from lcr.captioner import Captioner

VIEWS = ("full", "look", "ctrl", "det")


def prefix(text, cls):
    """Words before the noun phrase of the claimed word; None if the class is not in the text."""
    ws = claims.words(text); at = next((c.index for c in claims.extract_from_words(ws) if c.cls == cls), None)
    if at is None:
        return None
    span = subtract.phrase(ws, [t for _, t in nltk.pos_tag(ws)], at)
    return ws[:span[0] if span and span[0] else at]


def token_ids(cap, words):
    return cap.tok(" ".join(words).replace("tshirt", "t - shirt"), add_special_tokens=False)["input_ids"]


@torch.no_grad()
def regenerate(cap, embs, words):
    """Beam search from word prefixes of one token length under views of one size. embs: (V, N, 768); words: one list, or one per view."""
    words = words if words and isinstance(words[0], list) else [words] * len(embs)
    ids = [[cap.bos, *token_ids(cap, w)] for w in words]
    start = torch.tensor(ids, device=embs.device)
    out = cap.model.text_decoder.generate(input_ids=start, attention_mask=torch.ones_like(start), eos_token_id=cap.sep, pad_token_id=cap.pad,
                                          encoder_hidden_states=embs, encoder_attention_mask=torch.ones(embs.shape[:2], dtype=torch.long, device=embs.device),
                                          num_beams=3, do_sample=False, max_new_tokens=30, min_new_tokens=1)
    return cap.decode(out)


def candidates(row, claim):
    c = {"draft": " ".join(claims.words(row["draft"]))}
    c.update({f"cut{n}": t for n, t in enumerate(subtract.candidates(row["draft"], claim["cls"]))})
    if claim["rec_att"].get("substitute"):
        c["sub"] = subtract.rename(row["draft"], claim)
    return c


if __name__ == "__main__":
    margin = float(sys.argv[1]); lab = cache.load_json(OUT / "ai_labels.json"); rows = {r["id"]: r for r in cache.load_json(P / "A_B_lcr4.json")}
    W = [x for x in lab if x["label"] == "W"]; C = [x for x in lab if x["label"] == "C"]
    C = [C[j] for j in np.random.default_rng(config.SEED).choice(len(C), 60, replace=False)]
    cap = Captioner(decoder_weights=str(config.CACHE / "ckpt" / "decoder_A.pt")); mm = cache.open_blip("train"); out = []
    for x in W + C:
        r = rows[x["id"]]; c = next(c for c in r["claims"] if c["cls"] == x["cls"])
        if not c["rec_att"].get("regions"):
            continue
        im = data.load_image(r["id"]); full = torch.from_numpy(np.array(mm[data.parse_id(r["id"])[1]])).float().to(cap.dev)
        bx, _ = boxes(r, c, im.size, margin)
        z = dict(zip(("look", "ctrl", "det"), encode(cap, [crop(im, square(bx.get(v, bx["look"]), im.size, margin)) for v in ("look", "ctrl", "det")])))
        E = {"full": full, **{v: torch.cat([full, s]) for v, s in z.items()}}
        pre = prefix(r["draft"], x["cls"])
        new = dict(full=regenerate(cap, full[None], pre)[0], **dict(zip(z, regenerate(cap, torch.stack([E[v] for v in z]), pre))))
        cand = candidates(r, c) | {f"re_{v}": t for v, t in new.items()}
        score = {v: dict(zip(cand, subtract.fluency(cap, E[v], list(cand.values())).tolist())) for v in VIEWS}
        out.append(dict(id=r["id"], cls=x["cls"], word=c["word"], label=x["label"], draft=r["draft"], prefix=" ".join(pre), cand=cand, score=score))
        json.dump(out, open(OUT / f"rewrite_{margin}.json", "w"), indent=0)
        if len(out) % 20 == 0:
            print(len(out), flush=True); torch.mps.empty_cache()
    print("DONE", len(out))
