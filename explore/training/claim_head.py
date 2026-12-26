"""Decide keep / remove / replace per draft claim (CPU, about a minute). Writes decisions.json and head_report.json.

    OMP_NUM_THREADS=2 LCR_DEVICE=cpu python explore/training/claim_head.py

Extends LCR-A's arbiter (lcr/trust.py: same logistic fit, same 0.5 rule) with an image probe P(class mentioned | image)
fitted on half A only. The head is fitted on B_fit; B_fit rows get out-of-fold predictions; B_cal is only predicted.
Labels are the automatic reference proxy: "mentioned", not "true". Hence two policies: `head` acts on P < 0.5,
`strict` also needs the detector below its own threshold for the claim.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
from lcr import cache, claims, config, data, trust  # noqa: E402
from lcr.metrics import auroc  # noqa: E402
from lcr.region_evidence import GROUP, partition, proposal_logits  # noqa: E402
from lcr.vocab import CLASS_INDEX, CLASSES, KIND  # noqa: E402

FEATURES = ("det_margin", "lp", "vis_gain", "entropy", "lp_margin", "rel_pos", "owl_max", "prior", "probe", "stuff",
            "skip", "s4_contradicted")
SUB_FEATURES = ("owl_max", "prior", "probe", "s4_substitute")
WD, RIDGE = 0.1, 1e-3
row_of = lambda iid: data.parse_id(iid)[1]


def pooled_blip(n):
    """CLS + mean patch, read sequentially so that the 5 GB cache is never resident."""
    mm = np.load(cache.blip_path("train"), mmap_mode="r"); offset, shape = mm.offset, mm.shape; del mm
    out = np.zeros((n, 2 * shape[2]), np.float32)
    with open(cache.blip_path("train"), "rb") as f:
        f.seek(offset)
        for s in range(0, n, 50):
            b = min(50, n - s)
            x = np.fromfile(f, np.float16, b * shape[1] * shape[2]).reshape(b, *shape[1:]).astype(np.float32)
            out[s:s + b] = np.c_[x[:, 0], x[:, 1:].mean(1)]
    return out


def owl_max(ids, n):
    bundle = json.loads((config.RESULTS / "lcr_check4_bundle.json").read_text())
    q = np.load(config.CACHE / "owl" / bundle["query_file"]).astype(np.float32)
    owl, out = cache.OwlCache("train"), np.full((n, len(CLASSES)), -12., np.float32)
    for i in map(row_of, ids):
        prop = owl[i]
        if len(prop["objectness"]):
            out[i] = np.clip(proposal_logits(prop, q).max(0), -12, 3)
    return out


def probe(x, y, a):
    """Multi-label logistic regression on half A, applied to every image."""
    x = torch.tensor((x - x[a].mean(0)) / (x[a].std(0) + 1e-6)); t = torch.tensor(y[a])
    p = y[a].mean(0).clip(1e-3)
    w = torch.zeros(x.shape[1], y.shape[1], requires_grad=True)
    b = torch.tensor(np.log(p / (1 - p)), requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=60, history_size=5)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x[a] @ w + b, t, reduction="sum") / len(a) + WD * (w ** 2).sum()
        loss.backward(); return loss
    opt.step(closure)
    return (x @ w + b).detach().numpy()


def predict(m, x):
    return 1 / (1 + np.exp(-(m["w"][0] + ((x - m["mu"]) / m["sd"]) @ np.asarray(m["w"][1:]))))


def fit(x, y):
    m = trust.fit(x, y, RIDGE)
    m["sd"] = np.maximum(m["sd"], 1e-9)
    return m


def out_of_fold(x, y, img, cal):
    p, fold = np.zeros(len(y)), img % 5
    for f in range(5):
        te = ~cal & (fold == f)
        p[te] = predict(fit(x[~cal & (fold != f)], y[~cal & (fold != f)]), x[te])
    m = fit(x[~cal], y[~cal])
    p[cal] = predict(m, x[cal])
    return p, m


def main():
    torch.manual_seed(config.SEED)
    A, B = data.ids("A"), data.ids("B")
    n = data.num_images("train")
    y = np.zeros((n, len(CLASSES)), np.float32)
    for i in A + B:
        for c in claims.reference_classes(data.references(i)):
            y[row_of(i), CLASS_INDEX[c]] = 1
    a = np.array([row_of(i) for i in A])
    prior = np.log((y[a].sum(0) + 1) / (len(a) - y[a].sum(0) + 1))
    pr, owl = probe(pooled_blip(n), y, a), owl_max(B, n)
    rows = cache.load_json(config.CACHE / "pipeline" / "A_B_lcr4.json")
    sig = cache.load_json(config.CACHE / "pipeline" / "A_B_look4_capsig.json")
    confusion = json.loads((config.RESULTS / "lcr_check4_bundle.json").read_text())["confusion"]
    mates = {c: [d for v in confusion.values() if c in v for d in v if d != c] for c in CLASSES}
    x, ok, img, cal, key = [], [], [], [], []
    sx, sok, simg, scal, skey = [], [], [], [], []
    for r in rows:
        i, drafted = row_of(r["id"]), {c["cls"] for c in r["claims"]}
        for c in r["claims"]:
            if c["kind"] == "person" or c["cls"] not in sig[r["id"]]:
                continue
            e, s, k = c["rec_att"], sig[r["id"]][c["cls"]], CLASS_INDEX[c["cls"]]
            det = 0. if e.get("tau_claim") is None else e["s_image_veto"] - e["tau_claim"]
            x.append([det, s["lp"], s["vis_gain"], s["entropy"], s["margin"], s["rel_pos"], owl[i, k], prior[k], pr[i, k],
                      c["kind"] == "stuff", e["action"] == "skip", e["action"] in ("replace", "remove")])
            ok.append(y[i, k] > 0); img.append(i); cal.append(partition(r["id"]) == "cal"); key.append((r["id"], c["cls"], e))
            same = [d for d in c["blip_alts"] if GROUP[d] == GROUP[c["cls"]] and GROUP[d] in ("animal", "vehicle", "play")]
            for d in dict.fromkeys(mates[c["cls"]] + same):          # rival names only, never a merely co-present class
                if d not in drafted and KIND[d] != "person":
                    j = CLASS_INDEX[d]
                    sx.append([owl[i, j], prior[j], pr[i, j], e.get("substitute") == d])
                    sok.append((y[i, j] > 0, y[i, k] > 0)); simg.append(i); scal.append(cal[-1]); skey.append((len(key) - 1, j))
    x, ok, img, cal = np.array(x, float), np.array(ok), np.array(img), np.array(cal)
    p, model = out_of_fold(x, ok, img, cal)
    sx, sok, simg, scal = np.array(sx, float), np.array(sok), np.array(simg), np.array(scal)
    sp, sub_model = out_of_fold(sx, sok[:, 0], simg, scal)
    best = {}
    for q, k in zip(sp, skey):
        c, j = k
        if q >= .5 and q > best.get(c, (0,))[0]:
            best[c] = (float(q), CLASSES[j])
    decisions, report = {}, {}
    for t, (iid, cls, e) in enumerate(key):
        decisions.setdefault(iid, {})[cls] = dict(
            p=float(p[t]), detector_absent=bool(e["action"] in ("replace", "remove")), s4=e["action"],
            s4_substitute=e.get("substitute") or "", substitute=best[t][1] if t in best else "")
    s4 = np.array([k[2]["action"] in ("replace", "remove") for k in key])
    sub_ok = np.array([bool(t in best and y[img[t], CLASS_INDEX[best[t][1]]]) for t in range(len(key))])
    has_sub = np.array([t in best for t in range(len(key))])
    for part, m in (("B_fit_out_of_fold", ~cal), ("B_cal", cal)):
        rep = dict(claims=int(m.sum()), unsupported=int((~ok & m).sum()), auroc=auroc(p[m & ok], p[m & ~ok]))
        for name, act in (("s4", s4), ("strict", s4 & (p < .5)), ("head", p < .5)):
            h = act & m
            rep[name] = dict(acts=int(h.sum()), repairs=int((h & ~ok).sum()), losses=int((h & ok).sum()),
                             net_ceiling=100 * float((h & ~ok).sum() - (h & ok).sum()) / int(m.sum()),
                             substitutes=int((h & has_sub).sum()), substitutes_in_references=int((h & has_sub & sub_ok).sum()))
        report[part] = rep
    out = dict(note="automatic reference proxy; net_ceiling assumes every decision is executed exactly",
               features=FEATURES, weights=np.asarray(model["w"]).tolist(), sub_features=SUB_FEATURES,
               sub_weights=np.asarray(sub_model["w"]).tolist(), report=report)
    cache.save_json(out, HERE / "head_report.json"); cache.save_json(decisions, HERE / "decisions.json")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
