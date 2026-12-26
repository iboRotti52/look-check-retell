"""B0 and B0 with the right vectors for rare pieces ("rare"): paired numbers, and a blind sheet of pictures. CPU.

    python explore/roots/altyazici/pairs.py numbers           # -> pairs.json; also spelling.py's repair on the same pictures
    python explore/roots/altyazici/pairs.py sheet             # changed captions of the random 300 whose draft held no broken word, order of the two hidden -> scratch/pairs_<k>.jpg, pairs_key.json
    python explore/roots/altyazici/pairs.py open              # pairs_read.json {"1": "A" | "B" | "="} -> counts"""
from forget import *


def arms():
    return {k: cache.load_json(HERE / f"captions_{f}.json") for k, f in dict(B0="1", rare="1_itm_rare").items()}


def numbers():
    import eye_law as L
    from lcr import metrics
    first, bad = images(); C = arms(); C["spelling"] = C["B0"] | {i: v["new"] for k, v in cache.load_json(L.OUT / "spelling_fit.json").items() for a, i in [k.split("|")] if a == "draft" and i in C["B0"]}; metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); ev, R = L.ev(), {}
    for part, ids in (("random", first), ("broken", bad)):
        D = {i: L.C.words(C["B0"][i]) for i in ids}; m = {k: ev({i: L.C.words(c[i]) for i in ids}, D, {i: coco.row(i) for i in ids}, metric) for k, c in C.items()}; b = np.random.default_rng(415).integers(0, len(ids), (4000, len(ids))); q = lambda x: [round(float(v), 3) for v in (x.mean(), *np.quantile(x[b].mean(1), [.025, .975]))]
        for k in ("rare", "spelling"):
            R[f"{part} {k}"] = dict(CIDEr=q(m[k][:, 0] - m["B0"][:, 0]), U=q(L.C.utility(m[k])), removed=m[k].sum(0)[7:9].tolist(), added=m[k].sum(0)[9:11].tolist(), changed=sum(C[k][i] != C["B0"][i] for i in ids)); print(part, k, R[f"{part} {k}"])
        R[f"{part} rare - spelling"] = dict(CIDEr=q(m["rare"][:, 0] - m["spelling"][:, 0]), U=q(L.C.utility(m["rare"]) - L.C.utility(m["spelling"]))); print(part, "rare - spelling", R[f"{part} rare - spelling"])
    cache.save_json(R, HERE / "pairs.json")


def sheet():
    import textwrap
    import spelling
    from PIL import Image, ImageDraw, ImageFont
    first, _ = images(); C, words, r = arms(), spelling.lexicon(), np.random.default_rng(11); ids = [i for i in first if C["B0"][i] != C["rare"][i] and spelling.broken(C["B0"][i], words) is None][:36]; key = []; font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 20); W, H = 480, 470
    for s in range(0, len(ids), 12):
        S = Image.new("RGB", (4 * W, 3 * H), "white"); d = ImageDraw.Draw(S)
        for q, i in enumerate(ids[s:s + 12]):
            o = ["B0", "rare"][::1 if r.random() < .5 else -1]; key.append(dict(id=i, A=o[0], B=o[1])); im = data.load_image(i); im.thumbnail((W - 8, H - 130)); x, y = q % 4 * W, q // 4 * H; S.paste(im, (x + 4, y + 118)); d.multiline_text((x + 4, y + 2), "\n".join([f"#{s + q + 1}", *textwrap.wrap("A " + C[o[0]][i], 48)[:2], *textwrap.wrap("B " + C[o[1]][i], 48)[:2]]), "black", font)
        S.save(TMP / f"pairs_{s // 12 + 1}.jpg", quality=85)
    cache.save_json(key, HERE / "pairs_key.json"); print(len(ids))


def opened():
    K, J = cache.load_json(HERE / "pairs_key.json"), cache.load_json(HERE / "pairs_read.json"); w = [J[str(n + 1)] for n in range(len(K))]; print({k: sum(j != "=" and K[n][j] == k for n, j in enumerate(w)) for k in ("rare", "B0")}, "equal", w.count("=")); print("rare worse:", [(n + 1, K[n]["id"]) for n, j in enumerate(w) if j != "=" and K[n][j] == "B0"])


if __name__ == "__main__":
    coco.register(); dict(numbers=numbers, sheet=sheet, open=opened)[sys.argv[1]]()
