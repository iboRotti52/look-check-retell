"""Blind reading of the selection step: four arms in shuffled letters under each picture. python choice_judge.py make | score  (choice_labels.json {"1": {"A": 1-5, ...}})"""
from sheet import *

ARMS, KEY = ("rank", "look", "eye", "det"), Path(__file__).parent / "choice_key.json"
if sys.argv[1] == "make":
    X = cache.load_json(TMP / "meant_texts.json"); rng = np.random.default_rng(2029); S = [k for k in sorted(X) if len({X[k][a] for a in ("rank", "look", "eye")}) > 1 and X[k]["look"] != X[k]["rank"]]; seen, pick = set(), []
    for k in rng.permutation(len(S)):
        i = S[k].split("|")[1]
        if i not in seen and len(pick) < 36:
            seen.add(i); T = sorted({X[S[k]][a] for a in ARMS}); T = [T[j] for j in rng.permutation(len(T))]; pick.append(dict(key=S[k], id=i, texts=dict(zip("ABCD", T)), arm={a: "ABCD"[T.index(X[S[k]][a])] for a in ARMS}))
    cache.save_json(dict(eligible=len(S), items=pick), KEY); import textwrap as tw
    from PIL import Image, ImageDraw, ImageFont
    from lcr import data
    from named import fetch
    fetch([x["id"] for x in pick]); font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 18); W, H = 560, 600
    for s in range(0, len(pick), 6):
        Z = Image.new("RGB", (3 * W, 2 * H), "white"); d = ImageDraw.Draw(Z)
        for q, x in enumerate(pick[s:s + 6]):
            im = data.load_image(x["id"]); im.thumbnail((W - 10, 370)); a, b = q % 3 * W, q // 3 * H; Z.paste(im, (a + 5, b + 24)); d.text((a + 5, b + 2), f"#{s + q + 1}", "black", font); d.multiline_text((a + 5, b + 398), "\n".join(l for L, t in x["texts"].items() for l in tw.wrap(f"{L}: {t}", 62)), "black", font)
        Z.save(TMP / f"choice_{s // 6 + 1:02d}.jpg", quality=82)
    print(len(S), "eligible,", len(pick), "drawn")
else:
    K, J = cache.load_json(KEY)["items"], cache.load_json(Path(__file__).parent / "choice_labels.json"); V = np.array([[J[str(n + 1)][x["arm"][a]] for a in ARMS] for n, x in enumerate(K)], float); b = np.random.default_rng(415).integers(0, len(V), (4000, len(V))); g = lambda p, q: (lambda z: dict(better=int((z > 0).sum()), worse=int((z < 0).sum()), gap=[round(float(z.mean()), 2), *np.quantile(z[b].mean(1), [.025, .975]).round(2).tolist()]))(V[:, ARMS.index(p)] - V[:, ARMS.index(q)])
    R = dict(n=len(V), mean={a: round(float(m), 2) for a, m in zip(ARMS, V.mean(0))}, **{f"{p} - {q}": g(p, q) for p, q in (("look", "rank"), ("look", "eye"), ("look", "det"), ("eye", "rank"))}); print(R); cache.save_json(R, Path(__file__).parent / "choice.json")
