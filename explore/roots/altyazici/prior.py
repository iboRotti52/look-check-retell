"""Divide out the language habit when choosing among the captioner's own 50 captions: log p(caption | image) - lam * mean log(rate in Flickr8k half A / rate in COCO captions). CPU, stored pools of the doubted images; two folds (rates and lam from the other fold). -> prior.json

    python explore/roots/altyazici/prior.py          # expected before running: at most +0.01 CIDEr"""
from forget import *
from habits import bag, rates


def main():
    import eye_law as L
    from lcr import metrics
    pool = {i: q for i, q in cache.load_json(L.OUT / "seeing_edits_fit.json")["pool"].items() if q}; ids = sorted(pool); fold = np.random.default_rng(5).integers(0, 2, len(ids)); H = {i: coco.row(i)["captions"] for i in ids}; allc = {r["id"]: coco.row(r["id"])["captions"] for k in range(3) for r in cache.load_json(L.P / f"A_cocofit{k}_lcr4.json")}; fl = rates([c for i in data.ids("A") for c in data.references(i)], bag); LAM = (0., .1, .2, .3, .5, .75, 1.); pick = {l: {} for l in LAM}; R = {}
    for f in (0, 1):
        test = {i for i, g in zip(ids, fold) if g == f}; hum = rates([c for i in allc if i not in test for c in allc[i]], bag); h = lambda t: float(np.mean([np.log((fl.get(w, 0) + 1) / (hum.get(w, 0) + 1)) for w in bag(t)] or [0]))
        for i in test:
            H_ = {t: h(t) for t in pool[i]}
            for l in LAM:
                pick[l][i] = max(pool[i], key=lambda t: pool[i][t] - l * H_[t])
    cider = lambda C, q: metrics.caption_scores({i: C[i] for i in q}, {i: H[i] for i in q})["CIDEr"]; parts = [[i for i, g in zip(ids, fold) if g == f] for f in (0, 1)]; R["by lam"] = {str(l): float(cider(pick[l], ids)) for l in LAM}; best = [max(LAM, key=lambda l: cider(pick[l], parts[1 - f])) for f in (0, 1)]; chosen = {i: pick[best[f]][i] for f in (0, 1) for i in parts[f]}; R |= dict(chosen_lam=best, CIDEr_chosen=float(cider(chosen, ids)), CIDEr_plain=float(cider(pick[0.], ids)), changed=sum(chosen[i] != pick[0.][i] for i in ids), n=len(ids)); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); ev = L.ev(); m = {k: ev({i: L.C.words(C[i]) for i in ids}, {i: L.C.words(pick[0.][i]) for i in ids}, {i: coco.row(i) for i in ids}, metric) for k, C in (("plain", pick[0.]), ("chosen", chosen))}; d = m["chosen"][:, 0] - m["plain"][:, 0]; R["CIDEr difference, 95%"] = np.quantile(d[np.random.default_rng(415).integers(0, len(d), (3000, len(d)))].mean(1), [.025, .975]).round(4).tolist(); R |= {f"CHAIR_i {k}": float(100 * x.sum(0)[2] / x.sum(0)[1]) for k, x in m.items()} | {f"recall {k}": float(100 * x.sum(0)[5] / x.sum(0)[4]) for k, x in m.items()}; print(R); cache.save_json(R, HERE / "prior.json")


if __name__ == "__main__":
    coco.register(); main()
