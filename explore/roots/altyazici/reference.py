"""Is the library's BLIP text decoder right? A second implementation, written after Salesforce BLIP models/med.py (post-norm BERT decoder), on the same weights. -> printed only
Also: does a later word leak into an earlier one, and which parameters did the fine-tuning move most?"""
import glob

from forget import *


def run(sd, ids, img):
    import torch
    import torch.nn.functional as F
    g = lambda k: sd["text_decoder." + k].float(); lin = lambda x, k: x @ g(k + ".weight").T + g(k + ".bias"); ln = lambda x, k: F.layer_norm(x, (768,), g(k + ".weight"), g(k + ".bias"), 1e-12); B, T = ids.shape

    def att(x, mem, k, mask=None):
        q, key, v = (lin(y, f"{k}.self.{n}").view(B, -1, 12, 64).transpose(1, 2) for y, n in ((x, "query"), (mem, "key"), (mem, "value"))); s = q @ key.transpose(-1, -2) / 8
        s = s if mask is None else s.masked_fill(~mask, -1e4); return ln(lin((s.softmax(-1) @ v).transpose(1, 2).reshape(B, -1, 768), f"{k}.output.dense") + x, f"{k}.output.LayerNorm")
    x = ln(g("bert.embeddings.word_embeddings.weight")[ids] + g("bert.embeddings.position_embeddings.weight")[:T], "bert.embeddings.LayerNorm"); causal = torch.ones(T, T, dtype=torch.bool).tril()
    for n in range(12):
        k = f"bert.encoder.layer.{n}"; x = att(x, x, k + ".attention", causal); x = att(x, img, k + ".crossattention"); x = ln(lin(F.gelu(lin(x, k + ".intermediate.dense")), k + ".output.dense") + x, k + ".output.LayerNorm")
    x = ln(F.gelu(lin(x, "cls.predictions.transform.dense")), "cls.predictions.transform.LayerNorm"); return x @ g("cls.predictions.decoder.weight").T + g("cls.predictions.bias")


def main():
    import torch
    from safetensors.torch import load_file
    S = "data/hf_cache/hub/models--Salesforce--blip-image-captioning-base/snapshots/*/"; b = torch.load(glob.glob(str(ROOT / S / "pytorch_model.bin"))[0], map_location="cpu", mmap=True); s = load_file(glob.glob(str(ROOT / S / "model.safetensors"))[0]); print("the two weight files differ in", [k for k in b if k not in s or not torch.equal(b[k], s[k])][:5])
    first, bad = images(); ids = first + bad; m = np.load(EMB, mmap_mode="r"); i = next(i for i in ids if "giraffe" in coco.row(i)["captions"][0]); img = torch.from_numpy(np.array(m[[ids.index(i)]])).float(); cap = model(0.); ii, mask = cap.encode_captions([coco.row(i)["captions"][0].lower()])
    with torch.no_grad():
        a, r = cap.decoder_forward(ii, mask, img).logits, run(b, ii, img); print("library - reference, max logit difference", float((a - r).abs().max())); t = 4; print("later words leak:", float((cap.decoder_forward(ii[:, :t], mask[:, :t], img).logits - a[:, :t]).abs().max()))
    A = torch.load(config.CACHE / "ckpt/decoder_A.pt", map_location="cpu", mmap=True); d = {k: float((A[k] - b["text_decoder." + k]).norm() / b["text_decoder." + k].norm()) for k in A if A[k].is_floating_point()}
    for k in sorted(d, key=d.get)[::-1][:12]:
        print(k, round(d[k], 3))
    p, w = b["text_decoder.bert.embeddings.position_embeddings.weight"].norm(dim=1), b["text_decoder.bert.embeddings.word_embeddings.weight"].norm(dim=1); print("position norms", p[:16].numpy().round(2), p[30:34].numpy().round(3)); tok = cap.tok; print("word norms", {t: round(float(w[tok.convert_tokens_to_ids(t)]), 2) for t in ("dog", "man", "gi", "##raf", "##fe", "fr", "##is", "##bee", "##board", "bro", "##cco", "##li", "##zzled", "[SEP]")}, "median", float(w.median()))


if __name__ == "__main__":
    coco.register(); main()
