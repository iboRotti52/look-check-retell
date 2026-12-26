"""The blind judge of the test (protocol, 25 Dec 09:38, "Test hakemi"), from the archives of colab/run_exam.sh. Mac, CPU; the judge itself is a fresh Claude agent per round that sees only TAG_view (sheets and instructions, no key), or astra_judge.sh if the user allows it.

    python explore/learned/exam_judge.py unpack ~/Downloads/exam_coco.tgz ~/Downloads/exam_law.tgz ~/Downloads/exam_flickr.tgz      # -> output/exam_test, scores to results/; nothing of the development data is touched
    python explore/learned/exam_judge.py make [--rehearse]      # five sheets folders in output/judge and, beside each, TAG_view for the judge; --rehearse: cocodev and Flickr8k validation from output/reh_exam2
    python explore/learned/exam_judge.py read [--rehearse]      # all labels -> results/lcr_exam_judge.json
Rounds  COCO and Flickr8k test, our captioner and GIT: 200 random images (all, if fewer) on which two of draft / re-ranking / LCR differ. faults: 100 changed and 100 unchanged Flickr8k captions of our captioner at random, weighted to all captions. own: at most 200 images on which the Flickr8k-only row differs from the draft, our captioner and GIT together.
Reading LCR - B0: better / worse, interval, absent objects. LCR - rerank: superiority is claimed only if the interval lies above 0. LCR - one_eye (Flickr8k): what the eye taught by Flickr8k adds.
"""
import argparse
import shutil
import tarfile
from pathlib import Path

import numpy as np

import final_read as F
import judge_distinct as J
import lcr_rows as R
import own_data
from lcr import cache, config

HERE = Path(__file__).resolve().parent
RULES = """# The same for every judge
You are blind: the captions of one image come from different systems and you must not learn which is which. Open no other file or folder of the project, run no script of the project, use no other AI service, do not look for a key. Judge with your own eyes, sheet by sheet; enlarge a crop where something is small. Each caption is judged by itself, with the same strictness for all.
A clearly wrong action, number or word for a person (a man called a woman, a child called a man) is a clear error. What a still picture cannot settle (standing or slowly walking, the sex of a distant person) is not punished.
"""
SCORE_RULES = """A clearly wrong word for a person counts as `absent`. A readable misspelling is not broken but costs a point; a non-word that spoils the sentence is broken. Lost detail matters only a little: a shorter caption that is true may still be a 4 or 5.
Write labels.json next to the sheets folder; every number from 1 to LAST and exactly the printed letters.
"""
FAULT_RULES = """A clearly wrong word for a person is an `attribute` fault.
Write labels.json next to the sheets folder: {"1": {"A": {"object": 0, "action": 0, "count": 0, "attribute": 0, "broken": 0}, ...}, ...}; every number from 1 to LAST, exactly the printed letters and all five keys.
"""
ARMS, MOST, KINDS = ("B0", "rerank", "LCR"), 200, ("object", "action", "count", "attribute", "broken")
STEMS = {False: ([f"coco{k}" for k in range(5)], "test"), True: (["cocodev0", "cocodev1"], "validation")}


def rounds(rehearse):
    """{name: stems}"""
    c, f = STEMS[rehearse]; n = "rehearse" if rehearse else "test"; return {f"{n}_coco_beam": c, f"{n}_coco_git": [f"{s}-git" for s in c], f"{n}_flickr_beam": [f], f"{n}_flickr_git": [f"{f}-git"]}


def unpack(files, dst=None):
    dst = dst or config.ROOT / "output/exam_test"
    for f in files:
        with tarfile.open(f) as t:
            t.extractall(dst, filter="data")
    for p in [dst / f"results/{n}.json" for n in ("lcr_exam_coco", "lcr_eye_law_test", "lcr_exam_flickr_test", "lcr_exam_flickr_test-git")]:
        q = config.RESULTS / p.name
        if not p.exists():
            print("not in the archives yet:", p.name)
        elif not q.exists():
            q.write_bytes(p.read_bytes()); print("->", q)
        elif q.read_bytes() != p.read_bytes():
            raise SystemExit(f"{q} holds other numbers than the archive: a second reading of the test? Nothing replaced")


def source(rehearse):
    """All stored parts, the answers of the two eyes included, are read from the archive and not from the project."""
    d = config.ROOT / ("output/reh_exam2" if rehearse else "output/exam_test"); config.CACHE = d / "data/cache"; R.Y.P, R.Y.OUT = config.CACHE / "pipeline", d / "explore/combined/out"; own_data.OUT, own_data.EYE = R.Y.OUT, config.CACHE / "learned/own"


def texts(stems):
    T, n = {}, R.Y.C.words
    for s in stems:
        raw, r = {x["id"]: x["draft"] for x in cache.load_json(R.Y.P / f"A_{s}_lcr4.json")}, R.rows(s); assert set(raw) == set(r["system"]), s
        T |= {f"{s}|{i}": dict(B0=n(raw[i]), rerank=n(r["pool"][i]), LCR=n(r["system"][i]), **(dict(one_eye=n(r["one_eye"][i])) if "one_eye" in r else {})) for i in raw}
    return T


def own_tag(rehearse):
    return f"final_{'rehearse' if rehearse else 'test'}_own"


def own(stems):
    """Captions that the row "Flickr8k only" changed."""
    T, n = {}, R.Y.C.words
    for s in stems:
        raw, r = {x["id"]: x["draft"] for x in cache.load_json(R.Y.P / f"A_{s}_lcr4.json")}, own_data.rows(s); T |= {f"{s}|{i}": dict(B0=n(raw[i]), own=n(r[i])) for i in raw if n(raw[i]) != n(r[i])}
    return T


def from_coco(ids):
    """Only COCO pictures are fetched; those of Flickr8k are on this machine."""
    return [i for i in ids if i.startswith("coco")]


def sample(T, most=MOST):
    """At most so many, a random part fixed in advance (as final_judge.py)."""
    k = sorted(T); return {k[i]: T[k[i]] for i in sorted(np.random.default_rng(415).permutation(len(k))[:most])} if len(k) > most else T


def make(rehearse):
    import named
    if not rehearse:
        import exam
        exam.check_frozen()
    source(rehearse); fetch, jobs = named.fetch, {}
    for name, stems in rounds(rehearse).items():
        T = texts(stems); D = {i: t for i, t in T.items() if len(set(t.values())) > 1}; print(name, len(T), "captions,", len(D), "with a difference,", sum(t["LCR"] != t["rerank"] for t in D.values()), "between LCR and re-ranking"); jobs[f"final_{name}"] = (sample(D), ARMS + ("one_eye",) * ("flickr" in name))
        if name.endswith("flickr_beam"):
            q, share = strata(T); jobs[f"all_{name}_faults"] = (q, ("B0", "LCR")); cache.save_json(share, R.Y.OUT / f"judge_share_{name}.json")
    S_ = rounds(rehearse); f = [s for n in S_ if "_flickr_" in n for s in S_[n]]; O = own(f); print("Flickr8k-only Check:", len(O), "captions changed"); jobs[own_tag(rehearse)] = (sample(O), ("B0", "own"))
    if there := [t for t in jobs if (config.ROOT / "output/judge" / t).exists()]:
        raise SystemExit(f"already made: {there}; move the folders away first")
    for tag, (T, arms) in jobs.items():
        p = R.Y.OUT / f"judge_texts_{tag}.json"; cache.save_json(T, p); named.fetch = lambda ids: fetch(from_coco(ids)); J.make(tag, str(p), *arms)
    for t in jobs:
        o = config.ROOT / "output/judge" / t; v = o.with_name(f"{t}_view"); shutil.copytree(o / "sheets", v / "sheets"); faults = t.startswith("all_"); (v / "JUDGE.md").write_text((HERE / ("FAULTS.md" if faults else "JUDGE.md")).read_text().rstrip() + "\n\n" + RULES + (FAULT_RULES if faults else SCORE_RULES).replace("LAST", str(len(jobs[t][0])))); print("judge:", v, len(jobs[t][0]), "images")


def collect_labels(tag):
    """The judge writes TAG_view/labels.json; it is taken over once and only if it answers exactly the printed letters."""
    o = config.ROOT / "output/judge" / tag; src = o.with_name(f"{tag}_view") / "labels.json"
    if not (o / "labels.json").exists():
        K, L = cache.load_json(o / "key.json")["items"], cache.load_json(src); wrong = [n + 1 for n, k in enumerate(K) if set(L.get(str(n + 1), {})) != set(k["printed"])]
        if wrong or len(L) != len(K):
            raise SystemExit(f"{src}: missing or wrong letters at {wrong}")
        shutil.copy(src, o / "labels.json")


def faults(K, L, share):
    """Share of captions with at least one fault, draft and LCR, over ALL images. Changed and unchanged captions are drawn separately and weighted by how often they occur (share: the changed part); an unchanged caption has the same faults in both."""
    v = {a: np.array([[L[str(n + 1)][k["letters"][a]][f] > 0 for f in KINDS] for n, k in enumerate(K)]) for a in ("B0", "LCR")}; new = np.array([k["B0"] != k["LCR"] for k in K]); r = np.random.default_rng(415); n1, n0 = int(new.sum()), int((~new).sum()); W = np.zeros((5001, len(K)))
    W[0, new], W[0, ~new] = share / n1, (1 - share) / n0; W[1:, new], W[1:, ~new] = share * r.multinomial(n1, np.full(n1, 1 / n1), 5000) / n1, (1 - share) * r.multinomial(n0, np.full(n0, 1 / n0), 5000) / n0
    band = lambda q: [round(float(W[0] @ q), 2), *np.quantile(W[1:] @ q, [.025, .975]).round(2).tolist()]; x, y = (100. * v[a].any(1) for a in ("B0", "LCR"))
    return dict(changed=n1, unchanged=n0, share_changed=round(share, 4), any_fault_percent=dict(B0=band(x), LCR=band(y), LCR_minus_B0=band(y - x)), in_changed_captions=[round(float(q[new].mean()), 1) for q in (x, y)], repaired=int(((x > 0) & (y == 0)).sum()), spoiled=int(((x == 0) & (y > 0)).sum()), kinds={f: [band(100. * v[a][:, j]) for a in ("B0", "LCR")] for j, f in enumerate(KINDS)})


def strata(T, most=MOST):
    """Images for the fault count: up to half of them changed captions, the rest unchanged ones, both at random; and the changed share."""
    new = {i: t for i, t in T.items() if t["B0"] != t["LCR"]}; a = sample(new, most // 2); return a | sample({i: t for i, t in T.items() if i not in new}, most - len(a)), len(new) / len(T)


def read(rehearse):
    source(rehearse); names = list(rounds(rehearse)); [collect_labels(t) for t in (*(f"final_{n}" for n in names), f"all_{names[2]}_faults", own_tag(rehearse))]; Q = {n: F.rows(n) for n in names}; eyes = lambda n: [*F.PAIRS, ("LCR", "one_eye")] if "flickr" in n else None; O = {n: F.read(q, eyes(n)) for n, q in Q.items()}
    for d in ("coco", "flickr"):
        O[f"{d} together"] = F.read([x for n in names if f"_{d}_" in n for x in Q[n]], eyes(d))
    d = config.ROOT / "output/judge" / f"all_{names[2]}_faults"; K, L = cache.load_json(d / "key.json")["items"], cache.load_json(d / "labels.json"); assert all(set(L[str(n + 1)]) == set(k["printed"]) for n, k in enumerate(K)); O["faults"] = faults(K, L, cache.load_json(R.Y.OUT / f"judge_share_{names[2]}.json"))
    d = config.ROOT / "output/judge" / own_tag(rehearse); K, L = cache.load_json(d / "key.json")["items"], cache.load_json(d / "labels.json"); every = [(k["id"], {a: L[str(n + 1)][k["letters"][a]] for a in ("B0", "own")}, k) for n, k in enumerate(K)]
    for n, f in (("own, all", lambda k: True), ("own, our captioner", lambda k: "-git|" not in k["key"]), ("own, GIT", lambda k: "-git|" in k["key"])):
        O[f"Flickr8k-only Check: {n}"] = F.read([x for x in every if f(x[2])], [("own", "B0")])
    for n, o in O.items():
        print(n); [print("  ", k, v) for k, v in o.items()]
    cache.save_json(dict(judge="Claude, one fresh agent per round, blind (an AI judge)", rounds=O), config.RESULTS / ("lcr_exam_judge_rehearsal.json" if rehearse else "lcr_exam_judge.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["unpack", "make", "read"]); ap.add_argument("files", nargs="*"); ap.add_argument("--rehearse", action="store_true"); a = ap.parse_args(); unpack(a.files) if a.cmd == "unpack" else dict(make=make, read=read)[a.cmd](a.rehearse)
