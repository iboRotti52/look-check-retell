"""Everything the second claim stream needs for COCO words outside our list (protocol, "Kapsam"). GPU; reads images directly, no caches.

    python explore/combined/offlist_extract.py --split cocofit0 cocodev0 cocodev0-git [--limit 6]      # -> out/offlist_<split>.json
Per claim: Look's box (same attention rule, never told the class), the detector's best logit for the word, the share of 50
sampled captions that mention it, and the same rewrites as zoomed.py (Look's crop, an equal crop elsewhere, the phrase cut).
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; E = HERE.parent
sys.path[:0] = [str(HERE), str(E / "zoom"), str(E / "cem"), str(E / "evidence"), str(HERE.parents[1]), str(HERE.parents[1] / "scripts")]
from human_gate import coco_object  # noqa: E402
from lcr import cache, chair, claims, coco, config, data, naming, subtract, vocab  # noqa: E402

P, OUT, DRAWS, SKIP = config.CACHE / "pipeline", HERE / "out", 50, {"person", "orange"}


def positions(metric, ws):
    """COCO object -> index of its head word at its first mention, by the metric's own reading of the caption."""
    s, out, i = [metric.singular(w) for w in ws], {}, 0
    while i < len(s):
        pair = " ".join(s[i:i + 2]); two = pair in metric.double; o = metric.node.get(metric.double[pair] if two else s[i])
        if o:
            out.setdefault(o, i + two)
        i += 2 if two else 1
    return out


def offlist(metric, row):
    """[(object, word index)] the metric reads in the draft and no claim of our pipeline covers."""
    ws = claims.words(row["draft"]); have = {coco_object(row["draft"], c, metric) for c in row["claims"]}; seen = set(metric.mentions(row["draft"]))
    return ws, [(o, at) for o, at in positions(metric, ws).items() if o in seen - have - SKIP]


@contextmanager
def named(word, obj):
    """For one claim, our word list knows this word, so the phrase and cut rules apply to it unchanged."""
    old, kind = vocab.SURFACE_TO_CLASS.get(word), vocab.KIND.get(obj); vocab.SURFACE_TO_CLASS[word] = obj; vocab.KIND[obj] = "thing"
    try:
        yield
    finally:
        if old is None:
            del vocab.SURFACE_TO_CLASS[word]
        else:
            vocab.SURFACE_TO_CLASS[word] = old
        if kind is None:
            del vocab.KIND[obj]
        else:
            vocab.KIND[obj] = kind


def main():
    import torch
    import zoomed as Z
    from lcr import check, look, look_v4
    from lcr.captioner import Captioner
    from lcr.region_evidence import RegionChecker, candidates, proposal_logits
    ap = argparse.ArgumentParser(); ap.add_argument("--split", nargs="+", required=True); ap.add_argument("--limit", type=int); ap.add_argument("--bs", type=int, default=4); a = ap.parse_args()
    config.require_frozen(*a.split); coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); names = sorted(set(metric.node.values()) - SKIP)
    cap = Captioner(decoder_weights=str(config.CACHE / "ckpt" / "decoder_A.pt")); det = check.Detector(); q = det.text_embeddings([naming.WORD.get(n, n) for n in names]); heads = look_v4.selection()[0]["heads"]; rule = RegionChecker.load().bundle["look"]
    tok = lambda ws: [cap.bos, *cap.tok(" ".join(ws).replace("tshirt", "t - shirt"), add_special_tokens=False)["input_ids"]]
    for split in a.split:
        dst = OUT / f"offlist_{split}{'_limit' if a.limit else ''}.json"
        if dst.exists():
            continue
        todo = [(k, r, *offlist(metric, r)) for k, r in enumerate(cache.load_json(P / f"A_{split}_lcr4.json"))]; todo = [t for t in todo if t[3]][:a.limit]; out, by_len = {}, {}
        for b in range(0, len(todo), a.bs):
            part = todo[b:b + a.bs]
            with ThreadPoolExecutor(8) as ex:
                ims = list(ex.map(data.load_image, [r["id"] for _, r, _, _ in part]))
            full, props = Z.encode(cap, ims), det.proposals(ims); torch.manual_seed(config.SEED + 10**6 + b); torch.cuda.manual_seed_all(config.SEED + 10**6 + b)
            with torch.no_grad():
                enc = full.float().repeat_interleave(DRAWS, 0)
                s = cap.decode(cap.model.text_decoder.generate(input_ids=torch.full((len(enc), 1), cap.bos, dtype=torch.long, device=cap.dev), encoder_hidden_states=enc,
                               encoder_attention_mask=torch.ones(enc.shape[:2], dtype=torch.long, device=cap.dev), do_sample=True, top_p=.9, temperature=1., max_new_tokens=30, min_new_tokens=5, eos_token_id=cap.sep, pad_token_id=cap.pad))
            for n, (k, r, ws, found) in enumerate(part):
                said = [set(metric.mentions(t)) for t in s[n * DRAWS:(n + 1) * DRAWS]]; lg = proposal_logits(props[n], q).max(0)
                ids, mask = cap.encode_captions([r["draft"]]); ids = ids.to(cap.dev)
                with torch.no_grad():
                    attn, _ = cap.cross_attention(full[n:n + 1].float(), ids)
                words, pos = cap.word_alignment(ids[0]); assert words == ws, (words, ws)
                for o, at in found:
                    m = look.smooth_map(look_v4.attention_map(attn[0], pos[at], int(mask.sum()) - 1, heads), config.LOOK_RULES_BY_KIND["thing"]["sigma"]); top, _ = candidates(m, props[n], "thing", rule)
                    if not len(top):
                        continue
                    box = [float(v) for v in props[n]["boxes"][top[0]]]; e = out.setdefault(r["id"], {}).setdefault(o, dict(word=ws[at], at=at, box=box, score=float(lg[names.index(o)]), share=sum(o in x for x in said) / DRAWS))
                    with named(ws[at], o):
                        pre = tok(Z.locked(r["draft"], o)); e["cut"] = subtract.subtract(r["draft"], o, lambda t: subtract.fluency(cap, full[n:n + 1].float(), t))
                    by_len.setdefault(len(pre), []).append((r, o, box, pre))
            if b % 40 < a.bs:
                print(split, min(b + a.bs, len(todo)), "/", len(todo), flush=True)
        for v in by_len.values():
            for b in range(0, len(v), 16):
                part = v[b:b + 16]; ims = [data.load_image(r["id"]) for r, *_ in part]; full = Z.encode(cap, ims)
                fake = [dict(cls=o, rec_att=dict(regions=[dict(box=box)])) for _, o, box, _ in part]; views = [Z.boxes(dict(id=r["id"], claims=[]), c, im.size, Z.MARGIN)[0] for (r, *_), c, im in zip(part, fake, ims)]
                for tag, w in (("re_look", "look"), ("re_ctrl", "ctrl")):
                    z = Z.encode(cap, [Z.crop(im, Z.square(x.get(w, x["look"]), im.size, Z.MARGIN)) for im, x in zip(ims, views)])
                    for (r, o, _, _), t in zip(part, Z.finish(cap, torch.cat([full, z], 1), [x[3] for x in part])):
                        out[r["id"]][o][tag] = t
        cache.save_json(out, dst); print(split, "done", sum(map(len, out.values())), "claims", flush=True)


if __name__ == "__main__":
    main()
