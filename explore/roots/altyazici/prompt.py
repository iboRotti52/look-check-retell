"""The prompt BLIP's caption decoder was trained with ("a picture of "), which this project never gives it. Same images, same beam search. Mac, CPU, resumable.

    python explore/roots/altyazici/prompt.py pieces            # P(piece) with and without the prompt
    python explore/roots/altyazici/prompt.py write 0           # w as in forget.py -> captions_<w>p.json
"""
from forget import *

PROMPT = "a picture of"


def pieces():
    import torch
    first, bad = images(); ids = first + bad; m = np.load(EMB, mmap_mode="r"); T = [(i, c.lower()) for i in ids for c in coco.row(i)["captions"] if any(w in c.lower() for w in ("giraffe", "frisbee", "broccoli", "skateboard", "hydrant", "seagull", "sprinkle", "luggage"))][:120]; R = {}
    for w in (0., 1.):
        cap = model(w)
        for p in ("", PROMPT + " "):
            S = []
            for s in range(0, len(T), 20):
                q = T[s:s + 20]; ii, mask = cap.encode_captions([p + t for _, t in q])
                with torch.no_grad():
                    lp = cap.decoder_forward(ii, mask, torch.from_numpy(np.array(m[[ids.index(i) for i, _ in q]])).float()).logits.log_softmax(-1)
                S += [(toks[t], float(lp[b, t - 1, ii[b, t]].exp())) for b in range(len(q)) for toks in [cap.tok.convert_ids_to_tokens(ii[b].tolist())] for t in range(1, len(toks)) if toks[t].startswith("##")]
            R[f"w={w} prompt={bool(p)}"] = dict(mean=float(np.mean([v for _, v in S])), n=len(S), below_half=float(np.mean([v < .5 for _, v in S])), **{k: float(np.mean([v for a, v in S if a == k])) for k in ("##raf", "##fe", "##is", "##bee", "##cco", "##li")}); print(f"w={w} prompt={bool(p)}", {k: round(v, 3) for k, v in R[f"w={w} prompt={bool(p)}"].items()}, flush=True)
    cache.save_json(R, HERE / "prompt_pieces.json")


def write(w):
    import torch
    t0 = time.time(); ids, dst = sum(images(), []), HERE / f"captions_{w}p.json"; C = cache.load_json(dst) if dst.exists() else {}; m = np.load(EMB, mmap_mode="r"); todo = [n for n, i in enumerate(ids) if i not in C]; cap = model(float(w)) if todo else None
    for s in range(0, len(todo), 8):
        if time.time() - t0 > LIMIT:
            break
        q = todo[s:s + 8]; emb = torch.from_numpy(np.array(m[q])).float(); start = torch.tensor([[cap.bos, *cap.tok(PROMPT, add_special_tokens=False)["input_ids"]]]).repeat(len(q), 1)
        out = cap.model.text_decoder.generate(input_ids=start, attention_mask=torch.ones_like(start), eos_token_id=cap.sep, pad_token_id=cap.pad, encoder_hidden_states=emb, encoder_attention_mask=torch.ones(emb.shape[:2], dtype=torch.long), **config.GEN_KWARGS)
        for n, t in zip(q, cap.decode(out[:, start.shape[1]:])):
            C[ids[n]] = t
    cache.save_json(C, dst); print(w, "left", len(ids) - len(C))


if __name__ == "__main__":
    coco.register(); pieces() if sys.argv[1] == "pieces" else write(sys.argv[2])
