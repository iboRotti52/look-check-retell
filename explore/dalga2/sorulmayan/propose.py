"""The whole-caption reader as a last Check: a caption above the cut is replaced by the picture's stored caption with the least predicted fault, if the object eye, the verb eye and the lexicon accept it and the reader does not doubt it. CPU.
    python propose.py cocofit | cocodev      # numbers; cocodev also writes tmp/texts.json for judge_distinct.py (pictures no earlier round of this reader used)"""
import collections, sys
from reader import *
import spelling
import lcr_rows as R
OWN = ("beam", "s1", "s2", "n1", "n2"); LEX = spelling.lexicon()


def pools(split):
    """own captions of every picture: two nucleus examples, the two sampled drafts, and the 50 draws where the system has made them"""
    S = load(split); d = L(R.Y.OUT / f"sys_{split}.json")["doubted"]; f = ROOT / f"data/cache/learned/draws_{split}.json"; W50 = L(f) if f.exists() else {}
    return {i: list(dict.fromkeys([q[s] for s in OWN if s in q] + [norm(t) for t in (d.get(i, {}).get("pool") or {})] + [norm(t) for t in W50.get(i, {})])) for i, q in S.items()}


def accepted(i, t):
    E = eyes(i); return len(t.split()) >= 5 and spelling.broken(t, LEX) is None and all(p >= .5 for p in E.objects(i, t).values()) and all(p >= .2 for p in E.verbs(i, t).values())


def main(split):
    r = Reader(); out = {}; stat = collections.Counter(); used = {k["id"] for t in ("all_random", "ilk_ilkeler_dev") for k in L(J / t / "key.json")["items"]}
    for s in ([f"{split}{k}" for k in range(3 if split == "cocofit" else 2)]):
        C = {i: norm(t) for i, t in R.rows(s)["system"].items()}; Q = pools(s)
        for i, t in C.items():
            stat["captions"] += 1; p = r.p(i, t)
            if p <= r.cut: continue
            stat["doubted"] += 1; stat["with 50 draws"] += len(Q[i]) > 8; K = [(r.p(i, c), c) for c in Q[i] if c != t and accepted(i, c)]; K = [k for k in K if k[0] <= r.cut]
            if not K: stat["no accepted caption"] += 1; continue
            q, c = min(K); full = [k for k in K if len(k[1].split()) >= .8 * len(t.split())]; stat["changed"] += 1; stat["with a caption of at least 80% of the length"] += bool(full); stat["picture of an earlier round"] += i in used
            if i not in used: out[f"{split}|{i}"] = dict(short=c, LCR=t, reader=min(full)[1] if full else t, p=[round(p, 2), round(q, 2)])
    print(dict(stat)); w = lambda a: np.mean([len(v[a].split()) for v in out.values()]).round(1); print("words", w("LCR"), "->", w("reader"), "| predicted fault", np.mean([v["p"] for v in out.values()], 0).round(2)); return out


if __name__ == "__main__":
    setup([Eyes(f"cocofit{k}") for k in range(3)]); o = main(sys.argv[1]); [print(v["p"], v["LCR"], "=>", v["reader"]) for v in [v for v in o.values() if v["reader"] != v["LCR"]][:30]]
    if sys.argv[1] == "cocodev": cache.save_json(o, HERE / "tmp/texts.json"); print(len(o), "fresh pictures changed,", sum(v["reader"] != v["LCR"] for v in o.values()), "by the arm that keeps the length")
