"""How the decoder divides its cross-attention between the full image and Look's crop at the claimed word, and what the crop's CLS token does. B_fit."""
import json
import sys
from zoom import OUT, P, boxes, cache, config, crop, data, encode, next_logprobs, np, square, torch
from lcr.captioner import Captioner

rows = {r["id"]: r for r in cache.load_json(P / "A_B_lcr4.json")}; mm = cache.open_blip("train")
key = cache.load_json(OUT / "judge_key.json")["proxy"][:int(sys.argv[1])]
cap = Captioner(decoder_weights=str(config.CACHE / "ckpt" / "decoder_A.pt")); A, L = [], []
for k in key:
    r = rows[k["id"]]; c = next(c for c in r["claims"] if c["cls"] == k["cls"]); im = data.load_image(r["id"])
    full = torch.from_numpy(np.array(mm[data.parse_id(r["id"])[1]])).float().to(cap.dev); bx, _ = boxes(r, c, im.size, 1.2)
    z = dict(zip(("look", "ctrl"), encode(cap, [crop(im, square(bx[v], im.size, 1.2)) for v in ("look", "ctrl")])))
    ids = cap.encode_captions([r["draft"]])[0][:, :c["pos"]].to(cap.dev); line = []
    for v in ("look", "ctrl"):
        at, _ = cap.cross_attention(torch.cat([full, z[v]])[None], ids); at = at[0, :, :, -1].mean(1).cpu().numpy()     # layers x 1154
        line.append([at[:, 577:].sum(1), at[:, 577], at[:, 0]])
    A.append(line)
    pre, w = ids[0].tolist(), int(cap.encode_captions([r["draft"]])[0][0, c["pos"]])
    lp = next_logprobs(cap, [torch.cat([full, z["look"]]), torch.cat([full, z["look"][1:]]), torch.cat([full[1:], z["look"]]), full], [pre] * 4)
    L.append([x[w] for x in lp])
A, L = np.array(A), np.array(L); out = dict(n=len(L), crop_mass_by_layer=dict(look=A[:, 0, 0].mean(0).round(3).tolist(), ctrl=A[:, 1, 0].mean(0).round(3).tolist()),
    cls_mass=dict(crop=float(A[:, 0, 1].mean()), full=float(A[:, 0, 2].mean())), median_abs_change=dict(drop_crop_cls=float(np.median(abs(L[:, 1] - L[:, 0]))),
    drop_full_cls=float(np.median(abs(L[:, 2] - L[:, 0]))), add_crop=float(np.median(abs(L[:, 0] - L[:, 3])))))
json.dump(out, open(OUT / "attention.json", "w"), indent=1); print(json.dumps(out))
