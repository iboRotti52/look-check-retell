"""50 own captions with log-probabilities for the images in tmp/need.json, as eye_system.Writer.candidates draws them. Resumes.
    python pools.py 4                          # at most 4 minutes -> tmp/pools.json (this Mac, cocodev)
    python pools.py stems coco0 coco0-git ...    # GPU, after eye_system.py and verb_system.py: every doubted draft without stored captions -> explore/combined/out/own_<stem>.json"""
import sys, time, os
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / d) for d in ("explore/learned", "explore/combined", "explore/zoom", "explore/second_look", "explore/evidence", "", "scripts")]
import torch
import lcr_rows as R
from draws import log_prob
from claim_features import SAMPLING
from zoom import encode
from lcr import cache, coco, config, data
from lcr.captioner import Captioner
import retell
def load():
    coco.register(); return Captioner(decoder_weights=str(config.CACHE / "ckpt/decoder_A.pt"))
def need(stem):
    D, V = cache.load_json(R.Y.OUT / f"sys_{stem}.json"), cache.load_json(R.Y.OUT / f"verb_{stem}.json"); return sorted({*D["spelt"], *V} - set(D["doubted"]))
@torch.no_grad()
def draw(cap, i, own):
    full = encode(cap, [data.load_image(i)]).float(); n = retell.DRAWS; torch.manual_seed(retell.seed(i)); enc = full.repeat_interleave(n, 0)
    seq = cap.model.text_decoder.generate(input_ids=torch.full((n, 1), cap.bos, dtype=torch.long, device=cap.dev), encoder_hidden_states=enc, encoder_attention_mask=torch.ones(enc.shape[:2], dtype=torch.long, device=cap.dev), do_sample=True, max_new_tokens=30, min_new_tokens=5, eos_token_id=cap.sep, pad_token_id=cap.pad, **SAMPLING["n1"])
    T = list(dict.fromkeys([own, *cap.decode(seq)])); return {R.Y.C.words(t): round(float(v), 4) for t, v in zip(T, log_prob(cap, full, T))}
def drafts(images): return {r["id"]: r["draft"] for r in cache.load_json(config.CACHE / f"pipeline/A_{images}_lcr4.json")}
if __name__ == "__main__":
    t0 = time.time(); config.require_frozen(*(s.split("-")[0] for s in sys.argv[2:])); cap = load(); print("loaded on", cap.dev, flush=True)
    if sys.argv[1] == "stems":
        for s in sys.argv[2:]:
            dst = R.Y.OUT / f"own_{s}.json"
            if dst.exists(): continue
            own = drafts(s.split("-")[0]); out = {i: draw(cap, i, own[i]) for i in need(s)}; cache.save_json(out, dst.with_suffix(".part")); dst.with_suffix(".part").rename(dst); print(s, len(out), "pools", round(time.time() - t0), "s", flush=True)
    else:
        dst = HERE / "tmp/pools.json"; out = cache.load_json(dst) if dst.exists() else {}; own = drafts("cocodev0") | drafts("cocodev1")
        for i in cache.load_json(HERE / "tmp/need.json"):
            if time.time() - t0 > 60 * float(sys.argv[1]): break
            if i in out: continue
            try: out[i] = draw(cap, i, own[i])
            except FileNotFoundError: continue
        cache.save_json(out, dst); print(len(out), "stored,", round(time.time() - t0), "s")
