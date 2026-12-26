"""Blind judging tools (explore/ceilings/PLAN.md). CPU only.

  python explore/ceilings/judge.py make  --name dev1 --m 120 --ref B0=a.json,b.json --sys X=a.json,b.json --sys Y=... [--sheets] [--fetch]
  python explore/ceilings/judge.py human --name h1 --people 5 --per-pair 7 --ref B0=... --sys X=...
  python explore/ceilings/judge.py score --name dev1 --labels output/judge/dev1/labels_*.csv [--twin X=X@rand]
  python explore/ceilings/judge.py kappa --name h1 --labels human1.csv human2.csv ... [--ai ai.csv]

Caption files are coco_eval_*.json / retell_eval_*.json ({"captions": {id: text}}); shards of one system are comma separated.
Everything goes to output/judge/<name>/ : key.json (system names; the judge does not open it), items.json (blind), sheets/, judge.html.
Label CSV, one row per shown caption: item,annotator,caption,wrong_words,broken,false_statement,best,unsure
(caption a/b/c..; wrong_words separated by spaces, as printed; flags 0/1; best = 1 on every caption tied for best).
make and human print counts by letter-free totals only, never which caption belongs to which system.
"""
import argparse, base64, csv, glob, html, io, json, sys, textwrap, urllib.request
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R))
OUT = R / "output" / "judge"; ABC = "abcdefghij"; FIELDS = "item annotator caption wrong_words broken false_statement best unsure".split()

def norm(t):
    from lcr import claims
    return " ".join(claims.words(t))
def read(spec):
    name, files = spec.split("=", 1); caps = {}
    for f in files.split(","): caps.update(json.load(open(f))["captions"])
    return name, {i: norm(t) for i, t in caps.items()}
def loads(a):
    ref, r = read(a.ref); S = dict(read(s) for s in a.sys)
    for n, c in S.items():
        if set(c) != set(r): sys.exit(f"a system covers other images than the reference ({len(set(c) ^ set(r))} ids differ)")
    return ref, r, S
def images(ids, fetch):
    """{id: RGB image}; Flickr8k is read in small batches, COCO from data/coco/val2014."""
    from PIL import Image
    out, fl, coco = {}, {}, {}
    for i in ids:
        s, n = i.rsplit("_", 1); (coco if s.startswith("coco") else fl).setdefault(s, {})[int(n)] = i
    import pyarrow.parquet as pq
    for s, want in fl.items():
        base = 0
        for f in sorted(glob.glob(str(R / f"data/flickr8k/data/{s}-*.parquet"))):
            for b in pq.ParquetFile(f).iter_batches(64, columns=["image"]):
                if any(base <= k < base + len(b) for k in want):
                    for j, x in enumerate(b.to_pylist()):
                        if base + j in want: out[want[base + j]] = Image.open(io.BytesIO(x["image"]["bytes"])).convert("RGB")
                base += len(b)
    if coco:
        from lcr import coco as C
        miss = []
        for s, want in coco.items():
            for n, i in want.items():
                p = C.IMAGES / C.row(i)["file"]
                if not p.exists() and fetch:
                    p.parent.mkdir(parents=True, exist_ok=True); b = urllib.request.urlopen(f"http://images.cocodataset.org/val2014/{p.name}", timeout=60).read()
                    Image.open(io.BytesIO(b)).verify(); p.write_bytes(b)
                if p.exists(): out[i] = Image.open(p).convert("RGB")
                else: miss.append(p.name)
        if miss: sys.exit(f"{len(miss)} COCO images are not in {C.IMAGES}; rerun with --fetch to download exactly these, e.g. {miss[:2]}")
    return out
def build(ids, ref, r, S, samples, rng):
    items, key = [], []
    for n, i in enumerate(ids):
        caps = sorted({r[i], *(c[i] for c in S.values())}); rng.shuffle(caps); caps = [str(c) for c in caps]
        items.append(dict(item=f"{n:03d}", captions=caps))
        key.append(dict(item=f"{n:03d}", id=i, shown={s: ABC[caps.index(c[i])] for s, c in {ref: r, **S}.items()}, sample=[s for s in S if i in samples[s]]))
    return items, key
def save(d, items, key, meta):
    if (d / "key.json").exists(): sys.exit(f"{d} already holds a round; choose another --name")
    d.mkdir(parents=True, exist_ok=True); (OUT / ".gitignore").write_text("*\n")     # dataset images and keys never reach git
    json.dump(items, open(d / "items.json", "w"), indent=0); json.dump(dict(meta, key=key), open(d / "key.json", "w"), indent=0)
def changed(r, S): return {s: [i for i in r if c[i] != r[i]] for s, c in S.items()}

def make(a):
    from PIL import Image, ImageDraw, ImageFont
    ref, r, S = loads(a); rng = np.random.default_rng(a.seed); order = [sorted(r)[j] for j in rng.permutation(len(r))]; ch = {s: set(v) for s, v in changed(r, S).items()}
    samples = {s: [i for i in order if i in ch[s]][:a.m] for s in S}
    ids = sorted({i for v in samples.values() for i in v}); rng.shuffle(ids)
    items, key = build(ids, ref, r, S, samples, rng); d = OUT / a.name; im = images(ids, a.fetch) if a.sheets else {}
    save(d, items, key, dict(ref=ref, seed=a.seed, n_images=len(r), changed={s: len(v) for s, v in ch.items()}, sampled={s: len(v) for s, v in samples.items()}))
    with open(d / "labels_TEMPLATE.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(FIELDS)
        for t in items:
            for l, _ in zip(ABC, t["captions"]): w.writerow([t["item"], "", l, "", 0, 0, 0, 0])
    if a.sheets:
        (d / "sheets").mkdir(); font = ImageFont.load_default(14)
        for s in range(0, len(items), 6):
            sh = Image.new("RGB", (1230, 980), "white"); dr = ImageDraw.Draw(sh)
            for t, it in enumerate(items[s:s + 6]):
                x, y = (t % 3) * 410 + 5, (t // 3) * 490
                txt = f"#{it['item']}\n" + "\n".join("\n   ".join(textwrap.wrap(f"{l}) {c}", 54)) for l, c in zip(ABC, it["captions"]))
                dr.text((x, y + 2), txt, fill="black", font=font); top = 20 + 18 * txt.count("\n") + 4; g = im[ids[s + t]].copy(); g.thumbnail((400, 486 - top)); sh.paste(g, (x, y + top))
            sh.save(d / "sheets" / f"{s // 6:03d}.jpg", quality=85)
    print(f"{len(items)} items, {sum(len(t['captions']) for t in items)} captions -> {d}")

def human(a):
    ref, r, S = loads(a); s, = S; rng = np.random.default_rng(a.seed); pairs = list(combinations(range(1, a.people + 1), 2)); n = len(pairs) * a.per_pair
    ch = sorted(changed(r, S)[s]); ids = [ch[j] for j in rng.permutation(len(ch))][:n]
    if len(ids) < n: print(f"only {len(ids)} changed images; the last pairs share fewer")
    items, key = build(ids, ref, r, S, {s: set(ids)}, rng); im = images(ids, a.fetch); who = {}
    for t, i in zip(items, ids): t["people"] = pairs[int(t["item"]) % len(pairs)]
    d = OUT / a.name; save(d, items, key, dict(ref=ref, seed=a.seed, n_images=len(r), changed={s: len(ch)}, sampled={s: len(ids)}))
    pub = []
    for t, i in zip(items, ids):
        g = im[i].copy(); g.thumbnail((640, 460)); b = io.BytesIO(); g.save(b, "JPEG", quality=78)
        pub.append(dict(t, img=base64.b64encode(b.getvalue()).decode()))
    page = (Path(__file__).parent / "judge_page.html").read_text()
    (d / "judge.html").write_text(page.replace("__NAME__", json.dumps(a.name)).replace("__PEOPLE__", str(a.people)).replace("__ITEMS__", json.dumps(pub)))
    print(f"{len(items)} items, {sum(1 in t['people'] for t in items)} for person 1 -> {d / 'judge.html'}")

def labels(files):
    L = {}
    for f in files:
        for x in csv.DictReader(open(f, encoding="utf-8-sig")):
            k = (x["item"].zfill(3), x["annotator"], x["caption"])
            if k in L: sys.exit(f"duplicate label {k}")
            L[k] = dict(wrong=x["wrong_words"].split(), **{q: int(x[q] or 0) for q in ("broken", "false_statement", "best", "unsure")})
    return L
def nouns(t):
    import nltk
    from lcr import claims
    ws = claims.words(t); return {claims.word_class(w) if claims.word_class(w) not in (None, "person") else claims._lemma(w): w for w, g in nltk.pos_tag(ws) if g[:2] == "NN"}
MEASURES = ("wrong objects", "correct objects lost", "broken", "false statement", "better - worse")
def measure(ls, t, k, ref, s, who):
    """Output minus draft for one annotator and image."""
    c = dict(zip(ABC, t["captions"])); lr, lo = k["shown"][ref], k["shown"][s]; a, b = ls[t["item"], who, lr], ls[t["item"], who, lo]
    if lr == lo: return np.zeros(5)
    dn, on = nouns(c[lr]), nouns(c[lo]); lost = sum(q not in on and w not in a["wrong"] for q, w in dn.items())
    return np.array([len(b["wrong"]) - len(a["wrong"]), lost, b["broken"] - a["broken"], b["false_statement"] - a["false_statement"], b["best"] - a["best"]], float)
def boot(x, n=2000): return x[np.random.default_rng(415).integers(0, len(x), (n, len(x)))].mean(1)
def ready(a):
    d = OUT / a.name; K = json.load(open(d / "key.json")); T = {t["item"]: t for t in json.load(open(d / "items.json"))}; L = labels(a.labels); full = defaultdict(set)
    for (i, w, _), v in L.items(): full[i].add(w)
    for i, ws in full.items():
        for w in ws:
            miss = [l for l, c in zip(ABC, T[i]["captions"]) if (i, w, l) not in L]
            if miss: sys.exit(f"item {i} / {w}: captions {miss} not labelled")
            for l, c in zip(ABC, T[i]["captions"]):
                if set(L[i, w, l]["wrong"]) - set(c.split()): sys.exit(f"item {i}{l} / {w}: marked word is not in the caption")
            if not any(L[i, w, l]["best"] for l, _ in zip(ABC, T[i]["captions"])): sys.exit(f"item {i} / {w}: no best caption")
    return d, K, T, L, full
def score(a):
    d, K, T, L, full = ready(a); ref = K["ref"]; res = {}; rows = {}
    print(f"annotators: {sorted({w for _, w, _ in L})} | kind: {a.kind} | labelled {len(full)}/{len(T)} items | output minus {ref}, per changed caption [95% image bootstrap] | per 100 images")
    for drop in (False, True):
        print("\n-- without items ticked unsure --" if drop else "\n-- all labelled items --")
        for s in K["sampled"]:
            x = []
            for k in K["key"]:
                if s not in k["sample"] or k["item"] not in full: continue
                ws = [w for w in full[k["item"]] if not (drop and any(L[k["item"], w, l]["unsure"] for l, _ in zip(ABC, T[k["item"]]["captions"])))]
                if ws: x.append(np.mean([measure(L, T[k["item"]], k, ref, s, w) for w in ws], 0))
            if len(x) < 2: continue
            x = np.array(x); share = K["changed"][s] / K["n_images"]; b = boot(x); ci = np.quantile(b, [.025, .975], 0)
            if not drop: rows[s] = x
            print(f"{s}: n {len(x)}, changed {K['changed'][s]}/{K['n_images']}, better {int((x[:,4]>0).sum())} worse {int((x[:,4]<0).sum())} tie {int((x[:,4]==0).sum())}")
            for j, m in enumerate(MEASURES): print(f"    {m:22s} {x[:,j].mean():+.3f} [{ci[0,j]:+.3f}, {ci[1,j]:+.3f}]   {100*share*x[:,j].mean():+.2f} [{100*share*ci[0,j]:+.2f}, {100*share*ci[1,j]:+.2f}]")
            harm = x[:, 2] + x[:, 3] + x[:, 0]; v = "works" if ci[1, 0] < 0 and x[:, 4].mean() >= 0 and harm.mean() < 0 else "harmful" if ci[1, 4] < 0 else "undecided"
            print(f"    reading rule: {v}")
            res[s + (" (no unsure)" if drop else "")] = dict(n=len(x), share_changed=share, reading=v, **{m: dict(mean=float(x[:, j].mean()), ci95=ci[:, j].tolist()) for j, m in enumerate(MEASURES)})
    for p in a.twin:
        s, r_ = p.split("=")
        if s in rows and r_ in rows:
            i = np.random.default_rng(1); f = lambda x: x[i.integers(0, len(x), (2000, len(x)))].mean(1); q = np.quantile(f(rows[s]) - f(rows[r_]), [.025, .975], 0); m = rows[s].mean(0) - rows[r_].mean(0)
            print(f"\n{s} minus {r_}: " + "; ".join(f"{n} {m[j]:+.3f} [{q[0,j]:+.3f}, {q[1,j]:+.3f}]" for j, n in enumerate(MEASURES)))
    json.dump(dict(judge=a.kind, note="AI judgements are not human labels" if a.kind == "AI" else "human labels", systems=res), open(d / f"scores_{a.kind}.json", "w"), indent=1)
def cohen(p):
    from lcr.metrics import cohen_kappa
    if not p: return "n 0"
    x, y = zip(*p); return f"n {len(p)}, agreement {np.mean([i == j for i, j in p]):.2f}, kappa {cohen_kappa(list(x), list(y)):.2f}"
def kappa(a):
    d, K, T, L, full = ready(a); ref = K["ref"]; s, = K["sampled"]; key = {k["item"]: k for k in K["key"]}
    pref = lambda L_, i, w: (lambda v: "better" if v > 0 else "worse" if v < 0 else "tie")(L_[i, w, key[i]["shown"][s]]["best"] - L_[i, w, key[i]["shown"][ref]]["best"])
    def pairs(LA, wa, LB, wb, i):
        for l, _ in zip(ABC, T[i]["captions"]):
            for q, f in (("wrong object", lambda v: bool(v["wrong"])), ("broken", lambda v: v["broken"]), ("false statement", lambda v: v["false_statement"])): P[q].append((f(LA[i, wa, l]), f(LB[i, wb, l])))
        P["preference"].append((pref(LA, i, wa), pref(LB, i, wb)))
    P = defaultdict(list)
    for i, ws in full.items():
        if len(ws) == 2: w = sorted(ws); pairs(L, w[0], L, w[1], i)
    print("human-human"); [print(f"  {q:16s} {cohen(p)}") for q, p in P.items()]
    if a.ai:
        A = labels([a.ai]); w0 = {w for _, w, _ in A}.pop(); P = defaultdict(list)
        for i, ws in full.items():
            if (i, w0, "a") in A:
                for w in sorted(ws): pairs(A, w0, L, w, i)
        print("AI-human (each human label counts once)"); [print(f"  {q:16s} {cohen(p)}") for q, p in P.items()]

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sub = ap.add_subparsers(dest="cmd", required=True)
for c in ("make", "human", "score", "kappa"):
    p = sub.add_parser(c); p.add_argument("--name", required=True)
    if c in ("make", "human"): p.add_argument("--ref", required=True); p.add_argument("--sys", action="append", required=True); p.add_argument("--seed", type=int, default=415); p.add_argument("--fetch", action="store_true")
    else: p.add_argument("--labels", nargs="+", required=True)
    if c == "make": p.add_argument("--m", type=int, default=120); p.add_argument("--sheets", action="store_true")
    if c == "human": p.add_argument("--people", type=int, default=5); p.add_argument("--per-pair", type=int, default=7)
    if c == "score": p.add_argument("--twin", action="append", default=[]); p.add_argument("--kind", required=True, choices=["AI", "human"])
    if c == "kappa": p.add_argument("--ai")
a = ap.parse_args(); globals()[a.cmd](a)
