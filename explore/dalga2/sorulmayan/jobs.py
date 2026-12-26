"""Every (picture, caption) pair the matcher has to read -> tmp/jobs.json, most needed first. CPU, no score seen.
a: 200 random COCO captions of both arms and all stored captions of these pictures; b: 200 Flickr8k validation; c: exam.json (numbers, verbs) with one slot changed, and the 360 thing claims; d: every caption with a stored verdict, cocodev then cocofit."""
import glob, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / "explore/genel/ilk_ilkeler"), str(ROOT / "explore/roots/eylem_sayi"), str(ROOT / "explore/learned"), str(ROOT)]
sys.path.insert(0, str(ROOT / "explore/roots/eylem_sayi"))
import number as N  # before pool: another folder on its path also has a signals.py
import pool as P
import verb_system as VS, words as W
from lcr import cache, coco
coco.register(); norm = P.norm; J = ROOT / "output/judge"; L = cache.load_json


def slots(e):
    """{alternative word: caption} of one claim of exam.json"""
    t = norm(e["caption"]); out = {}
    if e["kind"] == "count":
        v = next((v for v in W.counts(t, P.metric).values() if v[2] == e["phrase"] or v[2] in e["phrase"] or e["phrase"] in v[2]), None)
        if v is None: return {}
        for b in range(4):
            if b not in N.allowed(v) and (s := N.renumber(t, v[2], b)) and s != t: out[N.WORD[b]] = s
    elif e["kind"] == "action":
        for r in VS.V.rivals(W.lemma(e["word"]) or ""):
            f = VS.inflect(r, e["word"])
            if f: out[r] = " ".join(f if w == e["word"] else w for w in t.split())
    return out


def main():
    A, B, C, Dd, Df = [], [], [], [], []; K = L(J / "all_random/key.json")["items"]; S = {}
    for s in ("cocodev0", "cocodev1"): S |= P.load(s)
    for k in K: A += [(k["id"], t) for t in dict.fromkeys([norm(k["B0"]), norm(k["LCR"]), *S[k["id"]].values()])]
    for k in L(J / "flickr_olcum/key.json")["items"]: B += [(k["id"], norm(k[a])) for a in ("B0", "LCR")]
    X = L(ROOT / "explore/roots/eylem_sayi/exam.json")["items"]; T = []
    for n, e in enumerate(X):
        s = slots(e); T.append(s); C += [(e["image"], t) for t in (norm(e["caption"]), *s.values())]
    cache.save_json(T, HERE / "tmp/slots.json"); print("claims with a slot", {k: (sum(bool(s) for s, e in zip(T, X) if e["kind"] == k), sum(e["kind"] == k for e in X)) for k in ("count", "action", "relation")})
    C += [(q["id"], norm(q["text"])) for q in L(J / "things/claims.json")] + [(k["id"], norm(k["caption"])) for k in L(J / "census/key.json")]
    for f in sorted(glob.glob(str(J / "*/key.json"))):
        K = L(f)
        if isinstance(K, dict) and "items" in K and (Path(f).parent / "labels.json").exists():
            for k in K["items"]:
                i = str(k.get("id", "")) if isinstance(k, dict) else ""
                for t in (k.get("printed") or {}).values() if i.startswith("coco") else ():
                    if norm(t): (Dd if i.startswith("cocodev") else Df).append((i, norm(t)))
    O = list(dict.fromkeys(A + B + C + Dd + Df)); print({n: (len(set(x)), len({i for i, _ in x})) for n, x in dict(a=A, b=B, c=C, dev=Dd, fit=Df).items()}, "together", len(O), "pairs", len({i for i, _ in O}), "pictures")
    cache.save_json([list(dict.fromkeys(x)) for x in (A, B, C, Dd, Df)], HERE / "tmp/jobs.json")


if __name__ == "__main__": main()
