"""The captioner's own other captions of a doubtful image: 50 nucleus draws, with their log-probability (protocol, "Yeniden anlatma"). GPU.

    python explore/learned/draws.py --split cocofit0      # images in explore/learned/doubtful.json -> data/cache/learned/draws_<split>.json
"""
import argparse
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent / "zoom")]
from claim_features import OUT, SAMPLING, HERE as _  # noqa: E402,F401
from lcr import cache, coco, config, data  # noqa: E402

DRAWS = 50


@torch.no_grad()
def log_prob(cap, emb, texts, bs=64):
    """Mean log-probability per token of each caption, given the image."""
    out = []
    for b in range(0, len(texts), bs):
        ids, mask = cap.encode_captions(texts[b:b + bs]); ids, mask = ids.to(cap.dev), mask.to(cap.dev); e = emb.expand(len(ids), -1, -1)
        lg = cap.model.text_decoder(input_ids=ids, attention_mask=mask, encoder_hidden_states=e, encoder_attention_mask=torch.ones(e.shape[:2], dtype=torch.long, device=cap.dev)).logits.float()
        lp = torch.log_softmax(lg[:, :-1], -1).gather(-1, ids[:, 1:, None])[..., 0]; m = mask[:, 1:].float(); out += ((lp * m).sum(1) / m.sum(1)).tolist()
    return out


def main():
    from lcr.captioner import Captioner
    from zoom import encode
    ap = argparse.ArgumentParser(); ap.add_argument("--split", nargs="+", required=True); ap.add_argument("--limit", type=int); a = ap.parse_args(); config.require_frozen(*a.split); coco.register(); cap = Captioner(decoder_weights=str(config.CACHE / "ckpt" / "decoder_A.pt")); ids = cache.load_json(HERE / "doubtful.json")
    for split in a.split:
        P, out = config.CACHE / "pipeline", {}; drafts = {r["id"]: r["draft"] for r in cache.load_json(P / f"A_{split}_lcr4.json")}
        for n, i in enumerate(ids[split][:a.limit]):
            emb = encode(cap, [data.load_image(i)]).float(); torch.manual_seed(config.SEED + int(i.split("_")[1]) + 5 * 10**6); enc = emb.repeat_interleave(DRAWS, 0)
            seq = cap.model.text_decoder.generate(input_ids=torch.full((DRAWS, 1), cap.bos, dtype=torch.long, device=cap.dev), encoder_hidden_states=enc, encoder_attention_mask=torch.ones(enc.shape[:2], dtype=torch.long, device=cap.dev), do_sample=True, max_new_tokens=30, min_new_tokens=5, eos_token_id=cap.sep, pad_token_id=cap.pad, **SAMPLING["n1"])
            texts = list(dict.fromkeys([drafts[i], *cap.decode(seq)])); out[i] = dict(zip(texts, log_prob(cap, emb, texts)))
            if n % 50 == 0:
                print(split, n, "/", len(ids[split]), len(texts), flush=True)
        OUT.mkdir(parents=True, exist_ok=True); cache.save_json(out, OUT / f"draws_{split}{'_limit' if a.limit else ''}.json"); cache.save_json({i: {str(k): t for k, t in enumerate(q)} for i, q in out.items()}, HERE / f"candidates_draws_{split}{'_limit' if a.limit else ''}.json")


if __name__ == "__main__":
    main()
