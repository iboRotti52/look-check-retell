"""The first scope of the proposal as a version of its own: the word-by-word chain (placed.py) in which only object words can be doubted; people, actions, numbers and colours are left alone (protocol, "Yalnız nesneler").
    build                       CPU, after placed.py doubt (and, to save time, after its writing steps): doubt.json from the same answers; what placed.py already wrote for the same word of the same caption is taken over
    write | believe | infill    GPU, only for the rest.   Folders chain_objects, v2_objects. Every step resumes and takes --part k/n."""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE)]
import placed as P  # noqa: E402

S, I, taught = P.S, P.I, P.taught


def object_words(t):
    """Positions of the object words of the fixed vocabulary (lcr.claims) and of COCO objects; no words for people."""
    from lcr import chair, claims, coco
    from offlist_extract import positions
    global M
    if "M" not in globals():
        M = chair.Chair.load(coco.ROOT / "chair_synonyms.txt")
    ws = t.split(); return {c.index for c in claims.extract_from_words(ws, dedupe=False) if c.kind != "person"} | {j for o, j in positions(M, ws).items() if o != "person"}


def build(a):
    n = int(a.part.split("/")[1]); taught.use("placed"); I0, D, W, B, F = S.load(S.OUT / "items.json"), S.merged("doubt"), S.merged("write"), S.merged("believe"), I.parts("infill"); R, old = {}, {}
    for i, t in S.pairs():
        k = f"{i}|{t}"; w = {int(j): x for j, x in D[k]["words"].items()}; w = {j: x for j, x in w.items() if j in object_words(t)}; j = max(w, key=w.get) if w else None; ws = t.split(); bad = w and w[j] > P.TAU
        R[k] = dict(wrong=w[j] - P.TAU if w else -9., repair=" ".join(ws[:j] + ["something"] + ws[j + 1 :]) if bad else t, words=w)
        if bad and R[k]["repair"] == D[k]["repair"] and k in W and k in F:
            old[k] = (W[k], F[k])
    taught.use("objects"); S.save(I0, S.OUT / "items.json"); S.save(R, S.OUT / "doubt.json"); x = (lambda s, q: s / (f"{q}_{0}.json" if n > 1 else f"{q}.json"))
    for p in range(n):
        f = S.OUT / (f"believe_{p}.json" if n > 1 else "believe.json"); f.exists() or S.save(B, f)
    for f, q in ((S.OUT / "write_9.json", 0), (I.OUT / "infill_9.json", 1)):
        f.exists() or S.save({k: v[q] for k, v in old.items()}, f)
    print(len(R), "captions,", sum(v["wrong"] > 0 for v in R.values()), "with a doubted object,", len(old), "taken over")


def rest(names):
    """The writing steps read the doubt file and skip only what their own part file holds; what was taken over is hidden from them."""
    done = set(S.load(S.OUT / "write_9.json")); full = S.merged; S.merged = lambda n: {k: v for k, v in full(n).items() if k not in done} if n == "doubt" else full(n); return done


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("step", choices=("build", "write", "believe", "infill")); p.add_argument("--part", default="0/1"); a = p.parse_args()
    from lcr import config, coco
    coco.register(); taught.use("placed" if a.step == "build" else "objects"); I0 = S.load(S.OUT / "items.json"); config.require_frozen(*{i.rsplit("_", 1)[0] for n in I0 for i in I0[n]}); a.names, a.again = list(I0), False
    if a.step == "build":
        build(a)
    elif a.step == "write":
        rest(I0); S.write(a)
    elif a.step == "believe":
        S.believe(a)
    else:
        done = rest(I0); D = S.merged("doubt"); full = S.load; S.load = lambda f: {n: {i: t for i, t in c.items() if f"{i}|{t}" in D} for n, c in full(f).items()} if f.name == "items.json" else full(f); I.run(a)
