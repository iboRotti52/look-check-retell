"""How sure is the decoder of each piece of a many-piece word, before and after the fine-tuning? Human captions, teacher forcing. -> pieces.json

    python explore/roots/altyazici/pieces.py
P(piece | human caption so far, image), mean over the human captions of our 340 images: first pieces, second pieces, third and later ones."""
from forget import *


def main():
    import torch
    first, bad = images(); ids = first + bad; m = np.load(EMB, mmap_mode="r"); R = {}; r = np.random.default_rng(1); P = [(n, coco.row(ids[n])["captions"][r.integers(5)]) for n in range(len(ids))]
    for w in (0., 1.):
        cap = model(w); p_ids = cap.model.text_decoder.bert.embeddings.position_ids; print("w", w, "position ids right:", bool((p_ids[0] == torch.arange(p_ids.shape[1])).all())); S, W = {}, {}; t0 = time.time()
        for s in range(0, len(P), 20):
            q = P[s:s + 20]; ii, mask = cap.encode_captions([t.lower() for _, t in q])
            with torch.no_grad():
                lp = cap.decoder_forward(ii, mask, torch.from_numpy(np.array(m[[n for n, _ in q]])).float()).logits.log_softmax(-1)
            for b in range(len(q)):
                toks = cap.tok.convert_ids_to_tokens(ii[b].tolist()); k = 0
                for t in range(1, int(mask[b].sum()) - 1):
                    k = k + 1 if toks[t].startswith("##") else 0; v = float(lp[b, t - 1, ii[b, t]].exp()); S.setdefault(min(k, 3), []).append(v)
                    if k:
                        word = "".join(x.replace("##", "") for x in toks[t - k:t + 1]); W.setdefault("|".join(toks[t - k:t + 1]), []).append(round(v, 3))
                        top = int(lp[b, t - 1].argmax()); W["|".join(toks[t - k:t + 1])].append(cap.tok.convert_ids_to_tokens(top))
        R[str(w)] = dict(mean={k: [float(np.mean(v)), len(v)] for k, v in sorted(S.items())}, words=W); print(R[str(w)]["mean"], round(time.time() - t0), "s")
    for k in sorted(R["0.0"]["words"], key=lambda k: -len(R["0.0"]["words"][k]))[:45]:
        print(k, "original", R["0.0"]["words"][k][:6], "A", R["1.0"]["words"][k][:6])
    cache.save_json(R, HERE / "pieces.json")


if __name__ == "__main__":
    coco.register(); main()
