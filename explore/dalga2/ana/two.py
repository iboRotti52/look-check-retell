"""Only a stated number is questioned: "two X" against three/several X (protocol, "Sayılar: tur sonucu ve son sınav"). Pictures whose number edits were ever shown to a judge are left out. CPU.   python two.py  -> output/judge/ana_two"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / "explore/dalga2/sorulmayan")]
import number_rule as M  # noqa: E402
from lcr import cache, config  # noqa: E402


def two(i, t):
    """the caption with "two X" told as three or several X, whichever the word eye finds likelier, or None"""
    E = M.eyes(i); w = lambda x: float(E.w[i][E.at[x]]) if x in E.at else 0.
    for o, ph, d in sorted(M.odds(i, t), reverse=True):
        if d == "two up" and o > 0 and " + " not in ph:
            s = M.N.renumber(t, ph, max((2, 3), key=lambda b: w(M.N.WORD[b])))
            if s and s != t and M.spelling.broken(s, M.LEX) is None:
                return s


if __name__ == "__main__":
    import judge_distinct as J
    M.setup([M.Eyes(f"cocofit{k}") for k in range(3)])
    R5, shown = ROOT / "explore/roots/eylem_sayi", set()
    for f in ("number_judge_key", "number_judge_up_key"):
        shown |= {t["image"] for t in cache.load_json(R5 / f"{f}.json")}
    shown |= {k["id"] for k in cache.load_json(ROOT / "output/judge/sorulmayan_number/key.json")["items"]}; T = {}
    for s, src in [(f"cocodev{k}-git", "GIT") for k in range(2)] + [(f"cocofit{k}", "beam") for k in range(3)]:
        C = M.R.rows(s)["system"] if src == "GIT" else {r["id"]: r["draft"] for r in cache.load_json(config.CACHE / f"pipeline/A_{s}_lcr4.json")}; n = 0
        for i, t in C.items():
            t = M.norm(t)
            if i not in shown and (e := two(i, t)):
                T[f"{src}|{i}"] = dict(LCR=t, number=e); n += 1
        print(s, len(C), "captions,", n, "edits", flush=True)
    p = HERE / "two_texts.json"; cache.save_json(T, p); [print(v["LCR"], "->", v["number"]) for v in list(T.values())[:8]]; J.make("ana_two", str(p), "LCR", "number")
