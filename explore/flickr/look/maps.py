"""BLIP decoder on stored patch features: signed heads (selected heads only) at every word of a caption. MPS, one model. -> tmp/maps_{human,draft}_{split}.pkl
Human captions: every reference sentence with a coloured garment/dog phrase that has human boxes."""
import pickle, sys, time
from count import *
import torch
from lcr import cache
from lcr.captioner import Captioner
from lcr.look_v4 import selection
heads = selection()[0]["heads"]; print("heads", heads)
cap = Captioner(str(config.CACHE / "ckpt/decoder_A.pt")); cap.model.vision_model.to("cpu"); dev = cap.dev


@torch.no_grad()
def run(jobs, split, name):
    F = cache.open_blip(split); out = {}; t = time.time()
    for s in range(0, len(jobs), 16):
        J = jobs[s:s + 16]; img = torch.from_numpy(np.stack([F[data.parse_id(i)[1]] for i, _ in J]).astype(np.float32)).to(dev); ids, m = cap.encode_captions([c for _, c in J]); ids = ids.to(dev)
        att, logit = cap.cross_attention(img, ids); T = m.sum(1).tolist(); lp = logit.log_softmax(-1)
        for b, (i, c) in enumerate(J):
            a = att[b, :, :, :, 1:].reshape(144, att.shape[3], 576)[heads]; n = T[b] - 1; a = a[:, :n]; signed = (a - a.mean(1, keepdim=True)).mean(0).clamp_min(0).cpu().numpy().astype(np.float16)  # step t (BOS = 0) predicts token t+1; mean over all non-SEP steps
            ws, pos = cap.word_alignment(ids[b, :T[b]].cpu()); out[i, c] = dict(words=ws, pos=pos, att=signed)
        if s % 800 == 0: print(name, s, len(jobs), round(time.time() - t), flush=True)
    pickle.dump(out, open(HERE / f"tmp/maps_{name}.pkl", "wb"))


def second():
    from edit import bare, swapped, text
    for split in ("B", "validation"):
        J = set()
        for j in pickle.load(open(HERE / f"tmp/which_{split}.pkl", "rb")):
            ws = claims.words(j["cap"]); J.add((j["id"], text(bare(ws, j["ci"], j["j"])[0])))
            if j["swap"]: J.add((j["id"], text(swapped(ws, j["ci"], j["j"], j["swap"][0])[0]))); J.add((j["id"], text(swapped(ws, j["ci"], j["j"], j["said"][0])[0])))
        for d in pickle.load(open(HERE / "tmp/items.pkl", "rb"))[split]: J.add((d["id"], text(bare(claims.words(d["draft"]), d["ci"], d["j"])[0])))
        run(sorted(J), "train" if split == "B" else split, f"second_{split}")


if __name__ == "__main__" and sys.argv[1:] == ["second"]: second(); sys.exit()
for split in ("B", "validation"):
    sp = "train" if split == "B" else split; J = []
    for i in data.ids(split):
        sent = human(i)[2]
        for l in sent.splitlines():
            raw = grounding._PHRASE.sub(lambda m: m.group(3), l).strip()
            if any(coloured(m.group(3)) for m in grounding._PHRASE.finditer(l)): J.append((i, raw.lower()))
    run(J, sp, f"human_{split}")
    D = sorted({(d["id"], d["draft"]) for d in pickle.load(open(HERE / "tmp/items.pkl", "rb"))[split]}); run(D, sp, f"draft_{split}")
