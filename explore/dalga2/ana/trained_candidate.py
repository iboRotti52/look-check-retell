"""The trained Retell's caption as one more candidate of one_repair.py.   python trained_candidate.py lp (Mac GPU, two minutes) | sheets (CPU)"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE)] + [str(HERE.parents[2] / d) for d in ("explore/zoom", "explore/second_look", "explore/evidence")]
import trained as T  # noqa: E402
from lcr import cache, claims, coco  # noqa: E402

O, n = T.O, T.n; LP = HERE / "trained_lp.json"


def lp():
    import torch
    from draws import log_prob
    W = O.Y.Writer(); out = {}
    for s in T.STEMS:
        for i, v in cache.load_json(T.RT / f"two_{s}.json").items():
            t = n(v["text"]["trained"])
            with torch.no_grad():
                out[f"{s}|{i}"] = [t, round(float(log_prob(W.cap, W.image(i)[1], [claims.hyphen(t) + "."])[0]), 4)]
        print(s, len(out), flush=True)
    cache.save_json(out, LP)


def sheets():
    import judge_distinct as J
    import named
    import numpy as np
    q, X, wins = cache.load_json(LP), {}, 0
    for s in T.STEMS:
        A = T.stem_rows(s); raw = {r["id"]: r["draft"] for r in cache.load_json(O.Y.P / f"A_{s}_lcr4.json")}; D = cache.load_json(O.Y.OUT / f"sys_{s}.json")["doubted"]; idf, E = cache.load_json(O.HERE / "say_idf.json"), O.Belief(s.split("-")[0]); m = 0
        for i, v in D.items():
            look = v["edits"]["re_look"]; pool = v["pool"] | ({look: v["lp"][look]} if look else {}); t = q.get(f"{s}|{i}"); new = O.choose(pool | ({t[0]: t[1]} if t else {}), E.ok(i, raw[i]), E.use(i), idf); new = n(T.once(new or raw[i]))
            if new != A[i]["LCR"]:
                X[f"{s}|{i}"] = dict(B0=A[i]["B0"], LCR=A[i]["LCR"], trained=new); m += 1
        print(s, len(D), "doubted, the trained caption wins in", m)
    p = HERE / "trained_candidate_texts.json"; cache.save_json(X, p); [print(v) for v in list(X.values())[::max(len(X) // 6, 1)]]; get = named.fetch; named.fetch = lambda ids: get([i for i in ids if i.startswith("coco")]); J.make("final_trained_candidate", str(p), "B0", "LCR", "trained")


if __name__ == "__main__":
    coco.register(); dict(lp=lp, sheets=sheets)[sys.argv[1]]()
