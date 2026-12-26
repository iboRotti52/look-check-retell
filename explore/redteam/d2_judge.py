"""Blind-judge rounds from the stored labels: totals, what the judge says about COCO's 'wrong' drafts, and nouns gained as well as lost."""
import csv, json, sys, collections; sys.path[:0] = [".", "scripts", "explore/redteam"]
import numpy as np, nltk
from lcr import claims
from d1_recompute import ment, TR
def nouns(t):
    w = claims.words(t); return {claims.word_class(x) if claims.word_class(x) not in (None, "person") else claims._lemma(x): x for x, g in nltk.pos_tag(w) if g[:2] == "NN"}
for rnd, ref, names in (("lcr2", "B0", ("LCR", "LCR2")), ("git", "GIT", ("LCR", "CUT"))):
    K = json.load(open(f"output/judge/{rnd}/key.json")); T = {t["item"]: t["captions"] for t in json.load(open(f"output/judge/{rnd}/items.json"))}
    L = {(x["item"].zfill(3), x["caption"]): x for x in csv.DictReader(open(f"output/judge/{rnd}/labels_AI.csv"))}
    for s in names:
        k = [x for x in K["key"] if s in x["sample"]]; r = []; cw = [0, 0]; det = collections.Counter(); real = [0, 0]
        for x in k:
            a, b = (L[x["item"], x["shown"][n]] for n in (ref, s)); ta, tb = (T[x["item"]]["abc".index(x["shown"][n])] for n in (ref, s)); wa, wb = a["wrong_words"].split(), b["wrong_words"].split(); na, nb = nouns(ta), nouns(tb)
            lost = sum(q not in nb and w not in wa for q, w in na.items()); gain = sum(q not in na and w not in wb for q, w in nb.items())
            r.append([len(wa), len(wb), lost, gain, int(b["best"]) - int(a["best"]), int(b["broken"]), int(b["false_statement"]), int(a["unsure"]) or int(b["unsure"])])
            bad = set(ment(ta)) - TR[x["id"]]
            if bad: cw[0] += 1; cw[1] += not wa; det.update(bad if not wa else [])
            # removals COCO counts as good, checked against the judge's marks on the draft
            out = set(ment(ta)) - set(ment(tb)) - TR[x["id"]]
            real[0] += len(out); real[1] += sum(any(o in ment(w) for w in wa) for o in out)
        r = np.array(r, float); net = r[:, 0] - r[:, 1] - r[:, 2] + r[:, 3]; W = np.random.default_rng(1).multinomial(len(r), np.ones(len(r)) / len(r), size=3000) / len(r); q = lambda v: np.quantile(W @ v, [.025, .975]).round(2)
        print(f"{rnd} {s}: n {len(r)} wrong {r[:,0].sum():.0f}->{r[:,1].sum():.0f}; correct nouns lost {r[:,2].sum():.0f}, new correct nouns {r[:,3].sum():.0f}; net right-minus-wrong per changed caption {net.mean():+.2f} {q(net)}")
        print(f"   better {(r[:,4]>0).sum()} worse {(r[:,4]<0).sum()} tie {(r[:,4]==0).sum()} mean {r[:,4].mean():+.2f} {q(r[:,4])}; broken {r[:,5].sum():.0f} false {r[:,6].sum():.0f} unsure items {r[:,7].sum():.0f}")
        print(f"   drafts COCO calls wrong {cw[0]}, judge marks no word at all {cw[1]}: {dict(det)}; wrong objects removed per COCO {real[0]}, judge marked that very word {real[1]}")
