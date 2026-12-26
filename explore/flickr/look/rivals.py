"""Two rivals without a place, on the swapped colours and on the draft errors. MPS, one model at a time. -> rivals_{split}.json"""
from swap import *
import torch
from lcr.captioner import Captioner


@torch.no_grad()
def lm(jobs, split):
    cap = Captioner(str(config.CACHE / "ckpt/decoder_A.pt")); cap.model.vision_model.to("cpu"); F = cache.open_blip(split); out = {}
    for s in range(0, len(jobs), 16):
        J = jobs[s:s + 16]; img = torch.from_numpy(np.stack([F[data.parse_id(i)[1]] for i, _, _ in J]).astype(np.float32)).to(cap.dev); ids, m = cap.encode_captions([t for _, t, _ in J]); lp = cap.decoder_forward(ids.to(cap.dev), m.to(cap.dev), img).logits.log_softmax(-1).cpu()
        for b, (i, t, k) in enumerate(J): p = cap.word_alignment(ids[b, :int(m[b].sum())])[1][k]; out[i, t, k] = float(lp[b, p - 1, ids[b, p]])
    del cap; torch.mps.empty_cache(); return out


@torch.no_grad()
def itm(jobs):
    from transformers import BlipForImageTextRetrieval, BlipProcessor
    N = "Salesforce/blip-itm-base-coco"; P = BlipProcessor.from_pretrained(N, local_files_only=True); M = BlipForImageTextRetrieval.from_pretrained(N, local_files_only=True).to(config.device()).eval(); by = collections.defaultdict(list); out = {}
    for i, t in jobs: by[i].append(t)
    for i, ts in by.items():
        ts = sorted(set(ts)); e = P(text=ts, return_tensors="pt", padding=True).to(M.device); v = by_v = M.vision_model(pixel_values=P(images=data.load_image(i), return_tensors="pt")["pixel_values"].to(M.device))[0].expand(len(ts), -1, -1)
        h = M.text_encoder(input_ids=e["input_ids"], attention_mask=e["attention_mask"], encoder_hidden_states=v, encoder_attention_mask=torch.ones(v.shape[:2], dtype=torch.long, device=M.device)).last_hidden_state[:, 0]; z = M.itm_head(h); z = (z[:, 1] - z[:, 0]).cpu().tolist()
        for t, x in zip(ts, z): out[i, t] = x
    return out


if __name__ == "__main__":
    split = sys.argv[1]; Q = queries(); sp = "train" if split == "B" else split; owl = cache.OwlCache(sp); B = pickle.load(open(HERE / f"tmp/maps_second_{split}.pkl", "rb")); T = pickle.load(open(HERE / f"tmp/drafts_{split}.pkl", "rb")); at = lambda m, k: norm(m["att"][m["pos"][k] - 1]); X = []
    for j in pickle.load(open(HERE / f"tmp/which_{split}.pkl", "rb")):
        if not j["swap"]: continue
        ws = claims.words(j["cap"]); b, bi = bare(ws, j["ci"], j["j"])
        for lab, col in ((1, j["said"][:1]), (0, j["swap"])):
            t, ti = swapped(ws, j["ci"], j["j"], col[0]); mt, mb = B[j["id"], text(t)], B[j["id"], text(b)]
            if mt["words"][:ti + 1] != t[:ti + 1] or mb["words"][:bi + 1] != b[:bi + 1]: continue
            S = Scene(owl[data.parse_id(j["id"])[1]], Q); X.append(dict(id=j["id"], y=lab, kind=j["kind"], t=text(t), b=text(b), ci=j["ci"], s=dict(look_colour=S.true(S.look(at(mt, j["ci"])), j["noun"], col), look_bare=S.true(S.look(at(mb, bi)), j["noun"], col))))
    for d in T: ws = claims.words(d["draft"]); X.append(dict(id=d["id"], y=None if d["wrong"] is None else int(not d["wrong"]), kind=d["kind"], t=d["draft"], b=text(bare(ws, d["ci"], d["j"])[0]), ci=d["ci"], draft=True, s={k: d["read"][k] for k in ("look_colour", "look_bare", "detector", "largest")}))
    L = lm(sorted({(x["id"], x["t"], x["ci"]) for x in X}), sp); I = itm(sorted({(x["id"], t) for x in X for t in (x["t"], x["b"])}))
    for x in X: x["s"] |= dict(captioner=L[x["id"], x["t"], x["ci"]], itm=I[x["id"], x["t"]] - I[x["id"], x["b"]])
    pickle.dump(X, open(HERE / f"tmp/rivals_{split}.pkl", "wb")); z = lambda k, K: np.array([x["s"][k] for x in K]); R = {}
    for name, f in dict(swap=lambda x: "draft" not in x, swap_wear=lambda x: "draft" not in x and x["kind"] != "dog", drafts_all=lambda x: "draft" in x, drafts_wear=lambda x: "draft" in x and x["kind"] != "dog").items():
        K = [x for x in X if f(x) and x["y"] is not None]; R[name] = table([x["s"] for x in K], [x["y"] for x in K], [x["id"] for x in K], ("look_colour", "look_bare"), ("captioner", "itm"))
    json.dump(R, open(HERE / f"rivals_{split}.json", "w"), indent=1); [print(k, v["n"], v["true"], v["auc"], v["gap"]) for k, v in R.items()]
