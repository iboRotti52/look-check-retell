"""The order of the proposal, word by word (protocol, "ÖNERİDEKİ SIRA"): Look finds the place of every content word, Check asks the frozen witness whether the word is right AT THAT PLACE, Retell repairs from the most doubtful word.
The writer, its candidates and the last reading are those of version two; only the doubt and the doubted word come from here.

    places                      GPU (captioner): boxes of every content word -> output/witness/chain_placed/places*.json
    ask --arm both              GPU (witness), --names ..; arms: both (photograph + place, the system), other (photograph + another place), photo, place
    doubt                       CPU: ask_both -> doubt.json in the form that the writing steps read
    write | believe | infill    GPU, as in version two, in the folders chain_placed and v2_placed
    report                      CPU: does the place help to tell wrong object words from right ones? -> places.json here
Every GPU step resumes and takes --part k/n."""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE), *(str(ROOT / d) for d in ("explore/v2", "explore/learned", "explore/combined", "explore/zoom", "explore/cem", "scripts", ""))]
import taught  # noqa: E402

S, I, SMALLEST = taught.S, taught.I, 336; TAU = 5.      # a word is doubted if log P(No) - log P(Yes) > TAU; set on cocodev0 so that as many captions are doubted as by reading the whole caption (protocol, 27 December)
CHAIN = ROOT / "output/witness/chain"
SKIP = set("""a an the of in on at to with and or but is are was were be being been by from for into onto up down over under near next front top back side behind beside besides between around through
across against along while as his her their its him them it he she they that this these those who which where some other others another each there something someone one ones s t out off away together
several many few lot very has have had do does doing not no than then so if all both either edge end middle bottom left right inside outside above below past toward towards during after before
picture pictures camera photo posing pose poses it's who's what how about like""".split())
QUESTION = 'Caption: "{t}"\n{pics} Is the word "{w}" in this caption correct for {what}? Answer with one word, Yes or No.'
PICS = dict(both=("The first picture is a photograph. The second is a close view of the place in it that the word \"{w}\" was written about.", "what is seen at this place"), photo=("Look at the photograph carefully.", "it"), place=("The picture is a close view of the place in a photograph that the word \"{w}\" was written about.", "what is seen here")); PICS["other"] = PICS["both"]


def content(ws):
    return [j for j, w in enumerate(ws) if w not in SKIP]


def question(arm, t, j):
    w = t.split()[j]; pics, what = PICS[arm]; return QUESTION.format(t=t, w=w, pics=pics.format(w=w), what=what)


def places(a):
    import torch
    import zoomed as Z

    import eye_system as Y
    from lcr import claims, coco, look, look_v4
    from lcr.region_evidence import candidates
    coco.register(); W = Y.Writer(); cap = W.cap; D, x = S.part([(f"{i}|{t}", i, t) for i, t in S.pairs()], a)

    @torch.no_grad()
    def one(i, t):
        im, full = W.image(i); ws = t.split(); ids, mask = cap.encode_captions([claims.hyphen(t) + "."]); attn, _ = cap.cross_attention(full, ids.to(cap.dev)); words, pos = cap.word_alignment(ids[0]); R = {}
        if words != ws:
            return R
        prop = W.X.det.proposals([im])[0]
        for j in content(ws):
            m = look.smooth_map(look_v4.attention_map(attn[0], pos[j], int(mask.sum()) - 1, W.X.heads), W.X.sigma); top, _ = candidates(m, prop, "thing", W.rule)
            if len(top):
                box = [float(v) for v in prop["boxes"][top[0]]]; view = Z.boxes(dict(id=i, claims=[]), dict(cls=ws[j], rec_att=dict(regions=[dict(box=box)])), im.size, Z.MARGIN)[0]; R[str(j)] = dict(look=box, other=[float(v) for v in view["ctrl"]] if "ctrl" in view else None)
        return R
    S.loop(D, S.OUT / f"places{x}.json", lambda B: {k: one(i, t) for k, i, t in B}, 8)


def view(im, box):
    import zoomed as Z
    from PIL import Image
    c = Z.crop(im, Z.square(box, im.size, Z.MARGIN)); return c if c.width >= SMALLEST else c.resize((SMALLEST, SMALLEST), Image.BICUBIC)


def ask(a):
    import torch
    W, pic, B0, I0 = S.Witness(), S.pictures(), S.merged("places"), S.load(S.OUT / "items.json"); key = "other" if a.arm == "other" else "look"
    D = sorted({(f"{i}|{t}|{j}", i, t, int(j)) for n in a.names for i, t in I0[n].items() for j, b in B0[f"{i}|{t}"].items() if b[key]})
    if a.objects:                                           # the comparison of the four views needs only words with a human object label
        O = objects(a.names); D = [d for d in D if d[0] in O]
    D, x = S.part(D, a)

    def wrong(B):
        M = []
        for _, i, t, j in B:
            im = pic(i); box = B0[f"{i}|{t}"][str(j)][key]; P = dict(both=lambda: [im, view(im, box)], other=lambda: [im, view(im, box)], photo=lambda: [im], place=lambda: [view(im, box)])[a.arm](); M.append([dict(role="user", content=[*(dict(type="image", image=p) for p in P), dict(type="text", text=question(a.arm, t, j))])])
        with torch.no_grad():
            lp = W.m(**W.P.apply_chat_template(M, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", processor_kwargs=dict(padding=True)).to(W.m.device), logits_to_keep=1).logits[:, -1].float().log_softmax(-1)
        return dict(zip([b[0] for b in B], (lp[:, W.no].logsumexp(1) - lp[:, W.yes].logsumexp(1)).tolist()))
    S.loop(D, S.OUT / f"ask_{a.arm}{x}.json", wrong, 32)


def doubt(a):
    """The most doubtful word becomes "something" in the correction, so that the writing steps start there. A caption without a doubted word is left alone."""
    A, B0, R = S.merged("ask_both"), S.merged("places"), {}
    for i, t in S.pairs():
        k = f"{i}|{t}"; w = {int(j): A[f"{k}|{j}"] for j in B0[k]}; j = max(w, key=w.get) if w else None; ws = t.split(); bad = w and w[j] > TAU
        R[k] = dict(wrong=w[j] - TAU if w else -9., repair=" ".join(ws[:j] + ["something"] + ws[j + 1 :]) if bad else t, words=w)
    S.save(R, S.OUT / "doubt.json"); print(len(R), "captions,", sum(v["wrong"] > 0 for v in R.values()), "doubted,", sum(x > TAU for v in R.values() for x in v["words"].values()), "of", sum(len(v["words"]) for v in R.values()), "words")


def seed(a):
    """The last reading asks the same question about many of the same captions as version one: those answers are taken over."""
    n = int(a.part.split("/")[1]); old = {k: v for f in sorted(CHAIN.glob("believe*.json")) for k, v in S.load(f).items()}
    for k in range(n):
        f = S.OUT / (f"believe_{k}.json" if n > 1 else "believe.json"); f.exists() or S.save(old, f)


def objects(names):
    """{image|caption|word index: 1 if people's COCO labels say that this object is absent}"""
    from lcr import chair, coco
    from offlist_extract import positions
    coco.register(); M, I0, R = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"), S.load(S.OUT / "items.json"), {}
    for n in names:
        if n.startswith("coco"):
            for i, t in I0[n].items():
                r = coco.row(i); G = M.ground_truth(r["objects"], r["captions"])
                for o, j in positions(M, t.split()).items():
                    if o != "orange" and t.split()[j] not in SKIP:
                        R[f"{i}|{t}|{j}"] = int(o not in G)
    return R


def auroc(s, y):
    import numpy as np
    from scipy.stats import rankdata
    s, y = np.asarray(s, float), np.asarray(y, bool); r = rankdata(s); n = y.sum(); return float((r[y].sum() - n * (n + 1) / 2) / (n * (~y).sum()))


def report(a):
    import numpy as np
    y = objects(a.names); V = {m: S.merged(f"ask_{m}") for m in PICS}; V = {m: v for m, v in V.items() if v}; K = sorted(k for k in y if all(k in v for v in V.values())); Y = np.array([y[k] for k in K]); X = {m: np.array([v[k] for k in K]) for m, v in V.items()}; ids = np.unique([k.split("|")[0] for k in K], return_inverse=True)[1]; rng = np.random.default_rng(415); at = [np.flatnonzero(ids == g) for g in range(ids.max() + 1)]
    draws = [np.concatenate([at[g] for g in rng.integers(0, len(at), len(at))]) for _ in range(1000)]; ci = lambda f: np.quantile([f(d) for d in draws], [.025, .975]).round(3).tolist(); R = dict(words=len(K), wrong=int(Y.sum()), arms={m: dict(auroc=round(auroc(x, Y), 3), ci95=ci(lambda d: auroc(x[d], Y[d])), doubted=int((x > 0).sum()), caught=int(((x > 0) & (Y == 1)).sum())) for m, x in X.items()})
    for q in ("other", "photo", "place"):
        if "both" in X and q in X:
            R[f"both - {q}"] = [round(auroc(X["both"], Y) - auroc(X[q], Y), 3), *ci(lambda d: auroc(X["both"][d], Y[d]) - auroc(X[q][d], Y[d]))]
    (HERE / "places.json").write_text(json.dumps(R, indent=1)); [print(k, v) for k, v in R.items()]


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("step", choices=("places", "ask", "doubt", "seed", "write", "believe", "infill", "report")); p.add_argument("--arm", default="both", choices=tuple(PICS)); p.add_argument("--names", nargs="+"); p.add_argument("--objects", action="store_true"); p.add_argument("--part", default="0/1"); a = p.parse_args(); taught.use("placed")
    from lcr import config
    I0 = S.load(S.OUT / "items.json"); a.names = a.names or list(I0); config.require_frozen(*{i.rsplit("_", 1)[0] for n in I0 for i in I0[n]}); a.again = False
    if a.step == "infill":
        I.run(a)
    elif a.step in ("write", "believe"):
        getattr(S, a.step)(a)
    else:
        globals()[a.step](a)
