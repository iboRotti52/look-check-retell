"""The AI reading of the 200 sheets (one reader, source hidden, no human captions or boxes seen) -> exam.json.
Everything looked at and not listed is `right`. Rules: an action is wrong if the picture shows the named subject doing something else; a number is wrong if a
person would count otherwise among the instances that matter (small background instances do not count; "group" needs three); unclear: arguable, or the object itself is wrong.
DROP: the claim is a parsing mistake ("a ski" of "a ski area") and does not enter the exam.
"""
import re

from sheets import SCRATCH, HERE_JSON  # noqa: F401
from lcr import cache

WRONG = {   # sheet number.claim: better word
    "2.1": "", "4.0": "on the wall", "8.0": "holding", "9.1": "two", "19.0": "touching", "24.0": "four", "39.2": "four", "40.1": "four", "42.2": "three", "44.2": "many", "46.2": "two", "48.1": "heading", "50.1": "two", "54.2": "three",
    "55.0": "working", "64.0": "standing", "64.2": "three", "65.0": "posing", "70.0": "lying", "71.1": "two", "71.2": "two", "75.0": "catching", "76.0": "adjusting", "78.0": "catching", "81.2": "bunch", "84.1": "three", "85.0": "touching", "89.0": "walking", "89.1": "two",
    "97.0": "riding", "103.1": "three", "105.0": "kitesurfing", "106.0": "sitting", "109.0": "walking", "113.0": "many", "115.0": "landing", "120.2": "four", "121.2": "two", "122.1": "on the wall", "122.2": "next to",
    "137.2": "two", "138.0": "surfing", "140.0": "sitting", "143.1": "people", "148.2": "two", "149.1": "four", "152.1": "playing", "158.0": "standing", "158.1": "batting", "160.0": "falling", "161.1": "several", "163.1": "looking at a laptop", "165.0": "walking", "167.3": "one",
    "171.1": "at", "172.0": "two", "174.1": "six", "176.0": "looking at a phone", "179.1": "two", "192.3": "two", "192.4": "two", "195.0": "sitting", "196.0": "near", "200.0": "lying"}
UNCLEAR = "4.1 11.1 26.0 54.0 60.1 72.0 78.1 84.0 97.1 97.2 109.1 114.1 123.0 132.0 134.0 136.1 137.0 137.1 157.0 175.2 180.1 185.1 192.1 198.0 198.2".split()
DROP = "25.0 39.1 58.1 63.1 64.1 72.2 101.1 114.2 130.1 152.0 159.1 167.1 169.0 172.1 182.2".split()

if __name__ == "__main__":
    K, out, seen = cache.load_json(SCRATCH / "key.json"), [], set()
    for x in K:
        for j, (kind, word, phrase, cls) in enumerate(x["claims"]):
            k = f"{x['n']}.{j}"; seen.add(k)
            if k not in DROP:
                lab = "wrong" if k in WRONG else "unclear" if k in UNCLEAR else "right"
                out.append(dict(sheet=k, image=x["id"], source=x["source"], caption=x["caption"], kind=kind, word=word, phrase=phrase, cls=cls, label=lab, better=WRONG.get(k, "") or None))
    assert set(WRONG) | set(UNCLEAR) | set(DROP) <= seen, (set(WRONG) | set(UNCLEAR) | set(DROP)) - seen
    cache.save_json(dict(reader="Claude (AI reading, not human annotation), one pass, 2026-12-24; source hidden; human captions and boxes not seen", rules=re.sub(r"\s+", " ", __doc__), items=out), HERE_JSON)
    from collections import Counter
    [print(a, b, dict(Counter(o["label"] for o in out if o["kind"] == a and o["source"] == b))) for a in ("action", "relation", "count") for b in ("beam", "n1")]
