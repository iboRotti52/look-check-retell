"""The two weight files of BLIP differ in one tensor, the bias of the output layer. Which one was trained? CPU.

    python explore/roots/altyazici/bias.py inspect
    python explore/roots/altyazici/bias.py pieces
    python explore/roots/altyazici/bias.py write 0             # w as in forget.py, with the trained bias -> captions_<w>b.json"""
import glob

from forget import *

SNAP = str(ROOT / "data/hf_cache/hub/models--Salesforce--blip-image-captioning-base/snapshots/*") + "/"


def trained():
    import torch
    b = torch.load(glob.glob(SNAP + "pytorch_model.bin")[0], map_location="cpu", mmap=True); return b["text_decoder.cls.predictions.decoder.bias"].float(), b["text_decoder.cls.predictions.bias"].float()


def fix(cap, w=0.):
    """Give the output layer the trained bias; what the fine-tuning added to the other one is kept."""
    import torch
    new, old = trained(); p = cap.model.text_decoder.cls.predictions
    with torch.no_grad():
        p.decoder.bias.add_(new - old)
    return cap


def inspect():
    from transformers import BertTokenizer
    new, old = trained(); d = new - old; tok = BertTokenizer.from_pretrained(glob.glob(SNAP + "vocab.txt")[0].rsplit("/", 1)[0]); t = tok.convert_ids_to_tokens(list(range(30522))); piece = np.array([x.startswith("##") for x in t]); dn = d.numpy()[:30522]; print("std new", float(new.std()), "old", float(old.std()), "diff", float(d.std()), "corr", float(np.corrcoef(new, old)[0, 1]), "mean diff of ## pieces", dn[piece].mean(), "of others", dn[~piece].mean())
    o = np.argsort(dn); print("lowest", [(t[k], round(float(dn[k]), 2)) for k in o[:25]]); print("highest", [(t[k], round(float(dn[k]), 2)) for k in o[::-1][:40]]); print({x: (round(float(new[tok.convert_tokens_to_ids(x)]), 2), round(float(old[tok.convert_tokens_to_ids(x)]), 2)) for x in ("a", "man", "dog", "the", ".", "[SEP]", "##raf", "##fe", "##is", "##bee", "##cco", "##li", "##s")})


def pieces():
    import torch
    first, bad = images(); ids = first + bad; m = np.load(EMB, mmap_mode="r"); T = [(i, c.lower()) for i in ids for c in coco.row(i)["captions"] if any(w in c.lower() for w in ("giraffe", "frisbee", "broccoli", "skateboard", "hydrant", "seagull", "sprinkle", "luggage"))][:120]; R = {}
    for w in (0., 1.):
        cap = model(w)
        for fixed in (0, 1):
            if fixed:
                fix(cap)
            S, L = [], []
            for s in range(0, len(T), 20):
                q = T[s:s + 20]; ii, mask = cap.encode_captions([t for _, t in q])
                with torch.no_grad():
                    lp = cap.decoder_forward(ii, mask, torch.from_numpy(np.array(m[[ids.index(i) for i, _ in q]])).float()).logits.log_softmax(-1)
                for b in range(len(q)):
                    toks = cap.tok.convert_ids_to_tokens(ii[b].tolist()); v = [float(lp[b, t - 1, ii[b, t]]) for t in range(1, int(mask[b].sum()))]; L += v; S += [(toks[t], np.exp(v[t - 1])) for t in range(1, len(v)) if toks[t].startswith("##")]
            k = f"w={w} trained_bias={bool(fixed)}"; R[k] = dict(mean=float(np.mean([v for _, v in S])), n=len(S), below_half=float(np.mean([v < .5 for _, v in S])), log_p_word=float(np.mean(L)), **{x: float(np.mean([v for a, v in S if a == x])) for x in ("##raf", "##fe", "##is", "##bee", "##cco", "##li")}); print(k, {a: round(v, 3) for a, v in R[k].items()}, flush=True)
    cache.save_json(R, HERE / "bias_pieces.json")


def write(w):
    import torch
    dst = HERE / f"captions_{w}b.json"; t0 = time.time(); ids = sum(images(), []); C = cache.load_json(dst) if dst.exists() else {}; m = np.load(EMB, mmap_mode="r"); todo = [n for n, i in enumerate(ids) if i not in C]; cap = fix(model(float(w))) if todo else None
    for s in range(0, len(todo), 8):
        if time.time() - t0 > LIMIT:
            break
        q = todo[s:s + 8]
        for n, t in zip(q, cap.decode(cap.generate(torch.from_numpy(np.array(m[q])).float()))):
            C[ids[n]] = t
    cache.save_json(C, dst); print(w, "left", len(ids) - len(C))


if __name__ == "__main__":
    coco.register(); dict(inspect=inspect, pieces=pieces, write=lambda: write(sys.argv[2]))[sys.argv[1]]()
