"""Input word vectors of BLIP's caption decoder: the library ties them to the output matrix. In BLIP they were shared with the text encoder. Put an encoder's vectors back (blip-itm-base-coco or blip-vqa-base, both on disk). CPU, resumable.

    python explore/roots/altyazici/embed.py pieces
    python explore/roots/altyazici/embed.py write 0 itm        # -> captions_<w>_itm.json"""
import glob

from forget import *

SRC = dict(itm="blip-itm-base-coco", vqa="blip-vqa-base")


def vectors(src):
    from safetensors import safe_open
    return safe_open(glob.glob(str(ROOT / f"data/hf_cache/hub/models--Salesforce--{SRC[src]}/snapshots/*/model.safetensors"))[0], "pt").get_tensor("text_encoder.embeddings.word_embeddings.weight").float()


def untie(cap, src, w=0.):
    """New input matrix = the encoder's vectors + what the fine-tuning added to the tied matrix (w > 0). The output matrix stays."""
    import torch
    emb = cap.model.text_decoder.bert.embeddings; out = emb.word_embeddings.weight; E = vectors(src)
    if w:
        A = torch.load(config.CACHE / "ckpt/decoder_A.pt", map_location="cpu", mmap=True)["bert.embeddings.word_embeddings.weight"]; E = E + (out.data - (out.data - w * A) / (1 - w) if w < 1 else A - plain())
    new = torch.nn.Embedding(*E.shape, _weight=E); new.weight.requires_grad_(False); emb.word_embeddings = new; return cap


def plain():
    from safetensors import safe_open
    return next(h.get_tensor(k).float() for f in glob.glob(str(ROOT / "data/hf_cache/hub/models--Salesforce--blip-image-captioning-base/snapshots/*/model.safetensors")) for h in [safe_open(f, "pt")] for k in h.keys() if k.endswith("text_decoder.bert.embeddings.word_embeddings.weight"))


def pieces():
    import torch
    first, bad = images(); ids = first + bad; m = np.load(EMB, mmap_mode="r"); T = [(i, c.lower()) for i in ids for c in coco.row(i)["captions"] if any(w in c.lower() for w in ("giraffe", "frisbee", "broccoli", "skateboard", "hydrant", "seagull", "sprinkle", "luggage"))][:120]; r = np.random.default_rng(2); T += [(i, coco.row(i)["captions"][r.integers(5)].lower()) for i in first[:100]]; R = {}
    for w, src in ((0., None), (0., "itm"), (0., "vqa"), (1., None), (1., "itm")):
        cap = model(w); cap = untie(cap, src, w) if src else cap; S, L = [], []
        for s in range(0, len(T), 20):
            q = T[s:s + 20]; ii, mask = cap.encode_captions([t for _, t in q])
            with torch.no_grad():
                lp = cap.decoder_forward(ii, mask, torch.from_numpy(np.array(m[[ids.index(i) for i, _ in q]])).float()).logits.log_softmax(-1)
            for b in range(len(q)):
                toks = cap.tok.convert_ids_to_tokens(ii[b].tolist()); v = [float(lp[b, t - 1, ii[b, t]]) for t in range(1, int(mask[b].sum()))]; L += v if s + b >= 120 else []; S += [(toks[t], np.exp(v[t - 1])) for t in range(1, len(v)) if toks[t].startswith("##")]
        k = f"w={w} input={src}"; R[k] = dict(mean=float(np.mean([v for _, v in S])), n=len(S), below_half=float(np.mean([v < .5 for _, v in S])), log_p_random=float(np.mean(L)), **{x: float(np.mean([v for a, v in S if a == x])) for x in ("##raf", "##fe", "##is", "##bee", "##cco", "##li")}); print(k, {a: round(v, 3) for a, v in R[k].items()}, flush=True)
    cache.save_json(R, HERE / "embed_pieces.json")


def one_sentence(cap):
    """After the full stop only the end: the fine-tuned decoder has seen its "." only as the wrong vector."""
    every = list(range(len(cap.tok))); dot = cap.tok.convert_tokens_to_ids("."); return dict(prefix_allowed_tokens_fn=lambda _, ids: [cap.sep] if ids[-1] == dot else every, min_new_tokens=1)


def seen(cap, least=5):
    """Which pieces the fine-tuning met at least `least` times (captions of Flickr8k half A)."""
    import torch
    n = torch.zeros(cap.model.text_decoder.bert.embeddings.word_embeddings.weight.shape[0], dtype=torch.long); ids = torch.tensor([t for c in cap.tok([c for i in data.ids("A") for c in data.references(i)], add_special_tokens=False)["input_ids"] for t in c]); n.index_add_(0, ids, torch.ones_like(ids)); n[[cap.bos, cap.sep, cap.pad]] = least; return n >= least


def rare_only(cap, src="itm"):
    """B0 as it is, but the right input vector for every piece the fine-tuning hardly met."""
    import torch
    old = cap.model.text_decoder.bert.embeddings.word_embeddings.weight.data.clone(); k = seen(cap); print(int((~k).sum()), "of", len(k), "vectors replaced"); cap = untie(cap, src, 1.); E = cap.model.text_decoder.bert.embeddings.word_embeddings.weight; E.data[k] = old[k]; return cap


def write(w, src, stop=""):
    """stop: "stop" ends the caption after the full stop; "rare": only the vectors of rare pieces are replaced."""
    import torch
    dst = HERE / f"captions_{w}_{src}{'_' * bool(stop)}{stop}.json"; t0 = time.time(); ids = sum(images(), []); C = cache.load_json(dst) if dst.exists() else {}; m = np.load(EMB, mmap_mode="r"); todo = [n for n, i in enumerate(ids) if i not in C]; cap = (rare_only(model(float(w)), src) if stop == "rare" else untie(model(float(w)), src, float(w))) if todo else None
    kw = one_sentence(cap) if todo and stop == "stop" else {}
    for s in range(0, len(todo), 8):
        if time.time() - t0 > LIMIT:
            break
        q = todo[s:s + 8]
        for n, t in zip(q, cap.decode(cap.generate(torch.from_numpy(np.array(m[q])).float(), **kw))):
            C[ids[n]] = t
    cache.save_json(C, dst); print(w, src, "left", len(ids) - len(C))


if __name__ == "__main__":
    coco.register(); pieces() if sys.argv[1] == "pieces" else write(*sys.argv[2:])
