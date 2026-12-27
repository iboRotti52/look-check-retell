"""The human round (protocol, "İnsan değerlendirmesi"): five team members, blind, two per picture.   CPU
    python explore/v2/human.py make --name NAME --texts texts.json [--people 5 --per-pair 10]      texts: {image: {arm: caption}} -> output/judge/NAME/judge.html, key.json
    python explore/v2/human.py read --name NAME --labels *.csv                                      -> explore/v2/human_NAME.json
    python explore/v2/human.py without --name NAME --person 2 --who 1=A 3=C ...                     the pictures of a person who does not take part go to the others, evenly; same pictures, captions and key"""
import argparse
import base64
import csv
import io
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(ROOT)]; ABC, GRADES = "abcdefghij", ("wrong", "small flaw", "right")


def make(a):
    from lcr import coco, data
    coco.register(); T = {i: t for i, t in json.loads(Path(a.texts).read_text()).items() if len(set(t.values())) > 1}; P = list(combinations(range(1, a.people + 1), 2)); rng = np.random.default_rng(2812); k = sorted(T); ids = [k[j] for j in rng.permutation(len(k))][: len(P) * a.per_pair]; items, key = [], []; d = ROOT / "output/judge" / a.name
    if (d / "key.json").exists():
        raise SystemExit(f"{d} already holds a round")
    for n, i in enumerate(ids):
        caps = sorted(set(T[i].values())); rng.shuffle(caps); im = data.load_image(i.split("|")[-1]).convert("RGB"); im.thumbnail((640, 460)); b = io.BytesIO(); im.save(b, "JPEG", quality=78); items.append(dict(item=f"{n:03d}", captions=list(map(str, caps)), people=P[n % len(P)], img=base64.b64encode(b.getvalue()).decode())); key.append(dict(item=f"{n:03d}", id=i, captions=list(map(str, caps)), shown={s: ABC[caps.index(c)] for s, c in T[i].items()}))
    d.mkdir(parents=True); (d / "key.json").write_text(json.dumps(dict(differ=len(T), items=key))); (d / "judge.html").write_text((HERE / "human_page.html").read_text().replace("__NAME__", json.dumps(a.name)).replace("__PEOPLE__", json.dumps([[p, f"Kişi {p}"] for p in range(1, a.people + 1)])).replace("__ITEMS__", json.dumps(items).replace("</", "<\\/"))); print(len(items), "pictures of", len(T), "that differ;", sum(1 in t["people"] for t in items), "for each person ->", d / "judge.html")


def share(items, person):
    """Every picture keeps two different people; the pictures of `person` are dealt to the others in turn."""
    rest = sorted({p for t in items for p in t["people"]} - {person}); seen = dict.fromkeys(rest, 0); out = []
    for t in items:
        if person in t["people"]:
            q = next(p for p in t["people"] if p != person); j = rest.index(q); new = rest[(j + 1 + seen[q] % (len(rest) - 1)) % len(rest)]; seen[q] += 1; t = {**t, "people": sorted((q, new))}
        out.append(t)
    return out


def without(a):
    d = ROOT / "output/judge" / a.name; s = (d / "judge.html").read_text(); m = "ALL="; items, _ = json.JSONDecoder().raw_decode(s[s.index(m) + len(m) :]); new = share(items, a.person); who = [[int(k), v] for k, v in (w.split("=", 1) for w in a.who)]
    assert sorted(k for k, _ in who) == sorted({p for t in new for p in t["people"]})
    (d / "judge.html").write_text((HERE / "human_page.html").read_text().replace("__NAME__", json.dumps(a.name)).replace("__PEOPLE__", json.dumps(who, ensure_ascii=False)).replace("__ITEMS__", json.dumps(new).replace("</", "<\\/"))); print(len(new), "pictures;", {n: sum(k in t["people"] for t in new) for k, n in who})


def kappa(x, y):
    c = np.zeros((3, 3))
    for i, j in zip(x, y):
        c[i, j] += 1
    c /= c.sum(); w = (np.subtract.outer(range(3), range(3)) / 2) ** 2; e = np.outer(c.sum(1), c.sum(0)); return 1 - float((w * c).sum() / max((w * e).sum(), 1e-12))


def read(a):
    K = {k["item"]: k for k in json.loads((ROOT / "output/judge" / a.name / "key.json").read_text())["items"]}; L = {}
    for f in a.labels:
        for x in csv.DictReader(open(f, encoding="utf-8-sig")):
            q = (x["item"].zfill(3), x["annotator"], x["caption"])
            if q in L:
                raise SystemExit(f"two labels for {q}")
            L[q] = int(x["grade"])
    G = {}
    for (i, w, l), g in L.items():
        G.setdefault(i, {}).setdefault(w, {})[l] = g
    for i, ws in G.items():
        for w, g in ws.items():
            assert set(g) == set(ABC[: len(K[i]["captions"])]), (i, w)
    arms = list(next(iter(K.values()))["shown"]); I = sorted(G); W = np.random.default_rng(415).multinomial(len(I), np.full(len(I), 1 / len(I)), 5000); mean = {s: np.array([np.mean([g[K[i]["shown"][s]] for g in G[i].values()]) for i in I]) for s in arms}; wrong = {s: np.array([np.mean([g[K[i]["shown"][s]] == 0 for g in G[i].values()]) for i in I]) for s in arms}; flaw = {s: np.array([np.mean([g[K[i]["shown"][s]] < 2 for g in G[i].values()]) for i in I]) for s in arms}
    band = lambda x: [round(float(x.mean()), 3), *np.quantile(W @ x / len(I), [.025, .975]).round(3).tolist()]; R = dict(judge="people (team members, blind)", pictures=len(I), people=sorted({w for g in G.values() for w in g}), arms={s: dict(grade=band(mean[s]), wrong=band(wrong[s]), any_flaw=band(flaw[s])) for s in arms}, pairs={})
    for s, t in combinations(arms, 2):
        m = np.array([K[i]["shown"][s] != K[i]["shown"][t] for i in I]); d = (mean[t] - mean[s])[m]; w = W[:, m]; R["pairs"][f"{t} - {s}"] = dict(differ=int(m.sum()), better=int((d > 0).sum()), worse=int((d < 0).sum()), tie=int((d == 0).sum()), grade=[round(float(d.mean()), 3), *np.quantile(w @ d / np.maximum(w.sum(1), 1), [.025, .975]).round(3).tolist()] if len(d) else None)
    two = [(ws[u][l], ws[v][l]) for ws in G.values() if len(ws) == 2 for u, v in [sorted(ws)] for l in ws[u]]; R["agreement"] = dict(captions=len(two), same=round(float(np.mean([x == y for x, y in two])), 3), weighted_kappa=round(kappa(*zip(*two)), 3)) if two else None; print(json.dumps(R, indent=1)); (HERE / f"human_{a.name}.json").write_text(json.dumps(R, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("cmd", choices=("make", "read", "without")); p.add_argument("--name", required=True); p.add_argument("--texts"); p.add_argument("--labels", nargs="*"); p.add_argument("--people", type=int, default=5); p.add_argument("--per-pair", type=int, default=10); p.add_argument("--person", type=int); p.add_argument("--who", nargs="*"); a = p.parse_args(); globals()[a.cmd](a)
