"""Candidate i: a colour belongs to a place. "a red car": is it the car that is red? Pixels only, no model. -> colour.json

    python explore/roots/look/colour.py
Proxy truth: the human captions give the same noun a colour; the draft's colour is right if one of them says it, wrong if they only say others. Nouns: every claim of the draft with a Look place (clothes, animals, vehicles, ...).
Places: look = Look's first box; det = the stored S4 detector box for the noun (`rec_det`); whole = all of the picture; elsewhere = a random proposal off Look's box.
"""
from base import *
from PIL import Image
from sklearn.metrics import roc_auc_score
from lcr import claims, data
from named import fetch

COL = dict(red="red", orange="orange", yellow="yellow", green="green", blue="blue", purple="purple", pink="pink", brown="brown", tan="brown", black="black", white="white", gray="gray", grey="gray", silver="gray", gold="yellow", blonde="yellow")


def coloured(text):
    """{noun class: set of colours said directly before it (up to two words between, "red and white" gives both)}"""
    ws, out = claims.words(text), {}
    for c in claims.extract(text):
        k, s = c.index - 1, set()
        while k >= 0 and c.index - k <= 5 and (ws[k] in COL or ws[k] in ("and", "striped", "small", "large", "big", "little", "double", "decker", "long", "short", "sleeved", "plaid", "sleeve", "old", "passenger")):
            ws[k] in COL and s.add(COL[ws[k]]); k -= 1
        s and out.setdefault(c.cls, (s, c.index))
    return out


def pixels(im):
    h, s, v = np.asarray(im.convert("HSV"), np.float32).transpose(2, 0, 1); h = h * 360 / 255; s, v = s / 255, v / 255; out = np.full(h.shape, "", object); grey = (s < .2); out[grey & (v > .75)] = "white"; out[grey & (v <= .75) & (v > .25)] = "gray"; out[v <= .25] = "black"; c = ~grey & (v > .25)
    for name, m in dict(red=(h < 15) | (h >= 345), orange=(h >= 15) & (h < 42), yellow=(h >= 42) & (h < 68), green=(h >= 68) & (h < 170), blue=(h >= 170) & (h < 258), purple=(h >= 258) & (h < 295), pink=(h >= 295) & (h < 345)).items():
        out[c & m] = name
    out[c & (((h >= 10) & (h < 45)) & (v < .6))] = "brown"; out[c & ((h < 15) | (h >= 330)) & (s < .5) & (v > .6)] = "pink"; return out


if __name__ == "__main__":
    J, skip = [], collections.Counter(); boxes = {}
    for n in range(3):
        q = np.load(config.CACHE / f"learned/probe_own_cocofit{n}.npz"); boxes |= {str(i): b.astype(np.float32) for i, b in zip(q["ids"], q["box"])}
        for src, tail in SRC.items():
            for r in cache.load_json(config.CACHE / f"pipeline/A_cocofit{n}{tail}_lcr4.json"):
                say = coloured(r["draft"])
                if not say:
                    continue
                ref = [coloured(c) for c in coco.row(r["id"])["captions"]]
                for c in r["claims"]:
                    if c["cls"] not in say or not c["rec_att"].get("regions"):
                        continue
                    h = [x[c["cls"]][0] for x in ref if c["cls"] in x]; mine = say[c["cls"]][0]
                    if not h:
                        skip["no human colour for it"] += 1; continue
                    J.append(dict(id=r["id"], src=src, cls=c["cls"], draft=r["draft"], said=sorted(mine), human=sorted(set.union(*h)), votes=len(h), wrong=not (mine & set.union(*h)), look=c["rec_att"]["regions"][0]["box"], det=(c.get("rec_det") or {}).get("box")))
    print(len(J), "coloured nouns with a human colour,", sum(j["wrong"] for j in J), "wrong;", dict(skip), {s: [sum(j["src"] == s for j in J), sum(j["src"] == s and j["wrong"] for j in J)] for s in SRC})
    if len(sys.argv) > 1:
        sys.exit()
    fetch([j["id"] for j in J]); rng, memo = np.random.default_rng(415), {}
    for j in J:
        if j["id"] not in memo:
            im = data.load_image(j["id"]); im.thumbnail((320, 320)); memo = {j["id"]: pixels(im)}
        P = memo[j["id"]]; H, W = P.shape; B = boxes[j["id"]]; far = np.flatnonzero(iou([j["look"]], B)[0] < .1); place = dict(look=j["look"], det=j["det"] or j["look"], whole=[0, 0, 1, 1], elsewhere=B[rng.choice(far)] if len(far) else j["look"])
        for k, b in place.items():
            x0, y0, x1, y1 = [int(v) for v in (b[0] * W, b[1] * H, np.ceil(b[2] * W), np.ceil(b[3] * H))]; p = P[max(y0, 0):max(y1, y0 + 1), max(x0, 0):max(x1, x0 + 1)].ravel(); near = {"gray": ("gray",), "white": ("white", "gray"), "black": ("black",)}; share = {c: np.isin(p, near.get(c, (c,))).mean() for c in j["said"]}; j["s_" + k] = float(-min(share.values())) if len(share) else 0.
    y = np.array([j["wrong"] for j in J]); ids = np.array([j["id"] for j in J]); u = np.unique(ids); pos = {i: np.flatnonzero(ids == i) for i in u}; bs = [np.concatenate([pos[i] for i in rng.choice(u, len(u))]) for _ in range(2000)]; s = {k: np.array([j["s_" + k] for j in J]) for k in ("look", "det", "whole", "elsewhere")}
    au = lambda k, b=slice(None): roc_auc_score(y[b], s[k][b]); R = dict(items=len(J), wrong=int(y.sum()), auc={k: round(au(k), 3) for k in s}, gaps={f"look - {k}": [round(au("look") - au(k), 3), *np.quantile([au("look", b) - au(k, b) for b in bs], [.025, .975]).round(3).tolist()] for k in ("det", "whole", "elsewhere")}, det_missing=sum(not j["det"] for j in J), same_place=round(float(np.mean([iou([j["look"]], [j["det"] or j["look"]])[0, 0] > .7 for j in J])), 3)); print(R); cache.save_json(dict(R, rows=J), Path(__file__).parent / "colour.json")
    [print(j["src"], j["id"], j["cls"], j["said"], "human", j["human"], j["votes"], "|", j["draft"]) for j in J if j["wrong"] and j["src"] == "beam"]
