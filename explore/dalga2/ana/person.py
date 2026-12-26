"""The person question for the main system: "is this the word that people use here?" for man, woman, boy, girl, from the word eye that the system already runs. No new model.
    python person.py count      # CPU: doubts on cocodev (ours, GIT), with what the human captions say as a rough look, not a label"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / d) for d in ("explore/learned", "explore/roots/eylem_sayi", "explore/combined", "")]
import lcr_rows as L  # noqa: E402
import one_repair as O  # noqa: E402
from lcr import cache, coco  # noqa: E402

WORDS = ("man", "woman", "boy", "girl"); FORMS = {f: w for w, q in dict(man="man guy gentleman", woman="woman lady", boy="boy", girl="girl").items() for f in q.split()}; LOW, HIGH, USE = .2, .5, .1      # the rule of verb_system.py, not tuned here


def doubt(eye, i, text):
    """(word, its share, rival, its share) or None. Only if the caption names one person: with several, the rival may be another of them."""
    ws = O.C.words(text).split(); at = [w for w in ws if w in FORMS]
    if len(at) != 1 or {"people", "men", "women", "boys", "girls", "children", "couple", "person", "child", "group"} & set(ws):
        return None
    p = {w: float(eye.p[i][eye.at[w]]) for w in WORDS}; s = sum(p.values()); w = FORMS[at[0]]; r = max((x for x in WORDS if x != w), key=p.get)
    return (at[0], round(p[w] / s, 2), r, round(p[r] / s, 2)) if p[w] / s < LOW and p[r] / s >= HIGH and p[r] >= USE else None


MALE = {"man", "boy"}; ADULT = {"man", "woman"}


def say(text, word, rival):
    """The caption with the rival written for the person word, and the pronouns that point to it."""
    ws = O.C.words(text).split(); k = ws.index(word); ws[k] = rival
    if k and ws[k - 1] in ({"little", "small"} if rival in ADULT else {"old", "older", "elderly"}):      # no "little man", no "old boy"
        del ws[k - 1]; k -= 1
    if (FORMS[word] in MALE) != (rival in MALE):
        m = dict(he="she", himself="herself", his="her", him="her") if rival not in MALE else dict(she="he", herself="himself", hers="his")
        for j in range(k + 1, len(ws)):
            if rival in MALE and ws[j] == "her":
                ws[j] = "him" if j + 1 == len(ws) or ws[j + 1] in {"in", "on", "at", "to", "and", "with", "from", "by", "as", "while", "near"} else "his"
            ws[j] = m.get(ws[j], ws[j])
    for j in range(len(ws) - 1):                                                # "an old man" -> "a boy"
        if ws[j] in ("a", "an") and j + 1 == k:
            ws[j] = "an" if ws[k][0] in "aeiou" else "a"
    return " ".join(ws)


if __name__ == "__main__":
    coco.register(); import collections; import re
    for s in () if sys.argv[1] == "texts" else ("cocodev0", "cocodev1", "cocodev0-git", "cocodev1-git"):
        eye = O.VS.Eye(s.split("-")[0]); raw = {r["id"]: r["draft"] for r in cache.load_json(O.Y.P / f"A_{s}_lcr4.json")}; K, _ = O.doubts(s); one = sum(sum(w in FORMS for w in O.C.words(t).split()) == 1 for t in raw.values()); D = {i: d for i, t in raw.items() if i not in K and (d := doubt(eye, i, t))}; agree = 0
        for n, (i, d) in enumerate(D.items()):
            c = [set(re.findall(r"[a-z]+", x.lower())) for x in coco.row(i)["captions"]]; own, riv = sum(d[0] in x for x in c), sum(d[2] in x for x in c); agree += riv > own
            if n < 5:
                print("  ", d, "|", raw[i], "| people:", own, "own,", riv, "rival")
        print(s, one, "captions name one person,", len(D), "doubted; more people write the rival:", agree, collections.Counter((d[0], d[2]) for d in D.values()).most_common(5))
    if sys.argv[1] == "texts":
        import judge_distinct as J
        T = {}
        for s in ("cocodev0", "cocodev1", "cocodev0-git", "cocodev1-git", "cocofit0", "cocofit1", "cocofit2"):
            eye = O.VS.Eye(s.split("-")[0]); raw = {r["id"]: r["draft"] for r in cache.load_json(O.Y.P / f"A_{s}_lcr4.json")}; K, _ = O.doubts(s); T |= {f"{s}|{i}": dict(B0=O.C.words(t), LCR=say(t, d[0], d[2])) for i, t in raw.items() if i not in K and (d := doubt(eye, i, t))}
        p = HERE / "person_texts.json"; cache.save_json(T, p); print(len(T)); [print(v["B0"], "=>", v["LCR"]) for v in list(T.values())[::9]]; J.make("final_person_coco", str(p), "B0", "LCR")
