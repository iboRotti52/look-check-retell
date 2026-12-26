"""Re-test E: repairs of the captions whose least believed object lies in [.5, a/(a+b)), by the present system's own code. cocodev, ours and GIT.
    python raise.py run SECONDS     # Mac GPU, behind the model lock -> tmp/raise.json, resumes
    python raise.py texts           # CPU: U on COCO labels, sheet texts -> tmp/raise_texts.json, raise.json"""
import json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "explore/learned"), str(ROOT / "explore/combined")]
import eye_system as Y  # noqa: E402
from lcr import cache, chair, coco, config  # noqa: E402
coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); B = Y.E.belief(); K = cache.load_json(ROOT / "explore/learned/eye_law_parameters.json"); TOP = K["a"] / (K["a"] + K["b"]); STEMS = ("cocodev0", "cocodev1", "cocodev0-git", "cocodev1-git"); DST = HERE / "tmp/raise.json"
def band(stem):
    im = stem.split("-")[0]; z = np.load(config.CACHE / "learned" / f"tag_{im}.npz"); seen = {str(i): dict(zip(map(str, z["names"]), map(float, v))) for i, v in zip(z["ids"], z["logits"])}; words = Y.captions(stem)["words"]; Q = {}
    for i, t in words.items():
        q = Y.judged(t, seen[i], metric, B)
        if q and .5 <= min(p for _, p in q) < TOP: Q[i] = (*min(q, key=lambda x: x[1]), t)
    return Q, seen
def run(limit):
    t0 = time.time(); out = json.load(open(DST)) if DST.exists() else {}; W = Y.Writer(); print("loaded", round(time.time() - t0), flush=True); memo, real_ = {}, {}; said = lambda t: memo.setdefault(t, frozenset(set(metric.mentions(t)) - {"orange"})); real = lambda t: real_.setdefault(t, Y.spelling.broken(t, W.words) is None)
    for s in STEMS:
        Q, seen = band(s); own = {r["id"]: r["draft"] for r in cache.load_json(Y.P / f"A_{s.split('-')[0]}_lcr4.json")}; print(s, len(Q), "in the band", flush=True)
        for i, (o, p, text) in Q.items():
            if f"{s}|{i}" in out: continue
            if time.time() - t0 > limit: print("time"); return
            e, pool, lp, box = W.candidates(i, text, o, own[i], metric); believe = lambda x: 0. if x == o else B(seen[i][x]); go = lambda look, cut: Y.first(text, o, pool, (look, cut), believe, said, real)
            out[f"{s}|{i}"] = dict(word=o, p=p, words=text, edits=e, lp=lp, pool=pool, system=go(e["re_look"], e["cut"])); json.dump(out, open(DST, "w")); print(round(time.time() - t0), s, i, o, round(p, 2), "|", text, "=>", out[f"{s}|{i}"]["system"], flush=True)
    print("done", len(out))
def truth(ids):
    a = cache.load_json(coco.ROOT / "instances_val2014.json"); name = {c["id"]: metric.node[c["name"]] for c in a["categories"]}; own = {coco.row(i)["image_id"]: i for i in ids}; T = {i: {o for t in coco.row(i)["captions"] for o in metric.mentions(t)} for i in ids}
    for x in a["annotations"]:
        if x["image_id"] in own: T[own[x["image_id"]]].add(name[x["category_id"]])
    return T
def texts():
    from once import once
    out, F = json.load(open(DST)), json.load(open(HERE / "tmp/finals.json")); T = truth({k.split("|")[1] for k in out}); S, R, d = {}, {}, {}; said = lambda t: set(metric.mentions(t)) - {"orange"}
    for k, v in out.items():
        s, i = k.split("|"); src = "GIT" if "git" in s else "beam"; now = Y.C.words(F[s]["system"][i]); new = once(v["system"]) if v["system"] != Y.C.words(v["words"]) else now; r = R.setdefault(src, dict(band=0, wrong=0, changed=0, out_wrong=0, out_right=0, in_wrong=0, in_right=0, changed_wrong=0)); r["band"] += 1; wrong = v["word"] not in T[i]; r["wrong"] += wrong
        if new == now: continue
        a, b = said(now), said(new); r["changed"] += 1; r["changed_wrong"] += wrong; r["out_wrong"] += len(a - b - T[i]); r["out_right"] += len((a - b) & T[i]); r["in_wrong"] += len(b - a - T[i]); r["in_right"] += len((b - a) & T[i]); d.setdefault(src, []).append(len(a - b - T[i]) - len((a - b) & T[i]) + len((b - a) & T[i]) - len(b - a - T[i])); S[f"{src}|{i}"] = dict(LCR=now, raised=new); print("WRONG" if wrong else "right", src, i, v["word"], round(v["p"], 2), "|", now, "=>", new)
    for src, x in d.items():
        q = np.array(x + [0] * (2000 - len(x))); R[src]["U"] = [round(100 * float(q.mean()), 2), (100 * np.quantile(q[np.random.default_rng(415).integers(0, 2000, (2000, 2000))].mean(1), [.025, .975])).round(2).tolist()]; print(src, R[src])
    cache.save_json(R, HERE / "raise.json"); cache.save_json(S, HERE / "tmp/raise_texts.json"); print(len(S), "captions for the judge")
if __name__ == "__main__":
    if sys.argv[1] == "run": run(float(sys.argv[2]))
    elif sys.argv[1] == "texts": texts()
    else: print({s: len(band(s)[0]) for s in STEMS}, TOP)
