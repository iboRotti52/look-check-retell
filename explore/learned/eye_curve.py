"""What makes Check work? (protocol, "Check'i ne çalıştırıyor?") The same claims judged by a detector, by the untrained backbone and by the eye trained on fewer labelled images.

    python explore/learned/eye_curve.py zero owl            # GPU -> data/cache/learned/curve/{zero,owl}_<split>.npz
    python explore/learned/eye_curve.py train 1000 4000 16000      # GPU, about 25 min on an A100 -> curve/n<images>_<split>.npz
    python explore/learned/eye_curve.py read                # CPU -> eye_curve.json
    python explore/learned/eye_curve.py system              # GPU: the same system with every Check on cocodev; then score (CPU)
"""
import sys

import numpy as np

import tagger as T
from lcr import cache, chair, coco, config, data, naming

STORE, SPLITS, EPOCHS = config.CACHE / "learned/curve", ("cocofit0", "cocofit1", "cocofit2", "cocodev0", "cocodev1"), {1000: 10, 4000: 6, 16000: 3}


def ids_of(s):
    return sorted(r["id"] for r in cache.load_json(config.CACHE / "pipeline" / f"A_{s}_lcr4.json"))


def zero(metric):
    """SigLIP 2 as released: similarity of the image to "This is a photo of a <object>."."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    names = T.names(metric); dev = config.device(); m = AutoModel.from_pretrained(T.BACKBONE, revision=T.REVISION).to(dev).eval(); tok = AutoTokenizer.from_pretrained(T.BACKBONE, revision=T.REVISION); out = lambda x: x if torch.is_tensor(x) else x.pooler_output
    with torch.no_grad():
        q = out(m.get_text_features(**tok([f"this is a photo of a {n}." for n in names], padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(dev))).float(); q = q / q.norm(dim=-1, keepdim=True)
        for s in SPLITS:
            I = ids_of(s); X = []
            for x in torch.utils.data.DataLoader(T.Images(I, data.load_image, 512), 32, num_workers=8):
                with torch.autocast(dev.type, torch.bfloat16):
                    v = out(m.get_image_features(pixel_values=x.to(dev))).float()
                X.append((v / v.norm(dim=-1, keepdim=True) @ q.T).cpu())
            np.savez_compressed(STORE / f"zero_{s}.npz", ids=I, names=names, logits=torch.cat(X).numpy()); print("zero", s, flush=True)


def owl(metric):
    from lcr import check
    from lcr.region_evidence import proposal_logits
    names = T.names(metric); det = check.Detector(); q = det.text_embeddings([naming.WORD.get(n, n) for n in names])
    for s in SPLITS:
        I = ids_of(s); X = []
        for b in range(0, len(I), 8):
            X += [np.asarray(proposal_logits(p, q)).max(0) for p in det.proposals([data.load_image(i) for i in I[b:b + 8]])]
        np.savez_compressed(STORE / f"owl_{s}.npz", ids=I, names=names, logits=np.array(X, np.float32)); print("owl", s, flush=True)


def train(sizes):
    """sizes: images or images:seed. Another seed: other images, another order, another start."""
    import torch
    from transformers import SiglipVisionModel
    rows_and_labels, build = T.rows_and_labels, T.build; keep = T.OUT
    for size in sizes:
        n, _, seed = str(size).partition(":"); n, seed = int(n), int(seed or 0); tag = f"n{n}" + (f"s{seed}" if seed else "")
        if all((STORE / f"{tag}_{s}.npz").exists() for s in SPLITS):
            continue
        T.OUT = STORE / tag; T.HERE = T.OUT; T.OUT.mkdir(parents=True, exist_ok=True)

        def other(seed=seed):
            torch.manual_seed(415 + seed); return T.Tagger(SiglipVisionModel.from_pretrained(T.BACKBONE, revision=T.REVISION), 80)
        T.build = other if seed else build

        def fewer(metric, n=n, seed=seed):
            fit, Y, held, Yh = rows_and_labels(metric); k = np.random.default_rng(415 + seed).permutation(len(fit))[:n]; k = k if seed else np.sort(k); return [fit[i] for i in k], Y[k], held[:1000], Yh[:1000]
        T.rows_and_labels = fewer; T.train(EPOCHS.get(n, 2), 24, 8, 2e-4); T.apply(SPLITS, 48, 8)
        for s in SPLITS:
            (T.OUT / f"tag_{s}.npz").rename(STORE / f"{tag}_{s}.npz")
    T.OUT, T.build = keep, build


def logistic(x, y):
    """P(present) = sigmoid(w x + b) by Newton steps."""
    X = np.stack([x, np.ones_like(x)], 1); t = np.zeros(2)
    for _ in range(60):
        p = 1 / (1 + np.exp(-X @ t)); H = (X * (p * (1 - p))[:, None]).T @ X + 1e-6 * np.eye(2); t = t + np.linalg.solve(H, X.T @ (y - p))
    return t


ARMS = ("owl", "zero", "n1000", "n4000", "n16000", "all")
SEEDS = tuple(f"n{n}s{s}" for n in (1000, 4000, 16000) for s in (1, 2)) + ("n78783s1",)


def system(metric, arms=ARMS):
    """The same system with another Check: only the logits and their calibration on cocofit change. GPU -> curve/out_<arm>/sys_<split>.json"""
    import types
    import eye_system as Y
    W, real, belief = Y.Writer(), Y.config, {}
    for a in arms:
        src = lambda s, a=a: config.CACHE / f"learned/tag_{s}.npz" if a == "all" else STORE / f"{a}_{s}.npz"; X, y = [], []
        for s in SPLITS[:3]:
            z = np.load(src(s)); nm = list(map(str, z["names"])); at = {str(i): v for i, v in zip(z["ids"], z["logits"])}
            for tail in ("",):                                                   # as the system: beam drafts of cocofit
                f = config.CACHE / "pipeline" / f"A_{s}{tail}_lcr4.json"
                for r in cache.load_json(f) if f.exists() else ():
                    m = coco.row(r["id"]); truth = metric.ground_truth(m["objects"], m["captions"])
                    for o in sorted(set(metric.mentions(r["draft"])) - {"orange"}):
                        X.append(float(at[r["id"]][nm.index(o)])); y.append(o in truth)
        X, y = np.array(X), np.array(y, float); mu, sd = X.mean(), X.std(); w, b = logistic((X - mu) / sd, y); belief[a] = [float(w / sd), float(b - w * mu / sd)]; root = STORE / f"as_{a}"; (root / "learned").mkdir(parents=True, exist_ok=True); Y.OUT = STORE / f"out_{a}"; Y.OUT.mkdir(exist_ok=True)
        for s in SPLITS[3:]:
            l = root / "learned" / f"tag_{s}.npz"; l.unlink(missing_ok=True); l.symlink_to(src(s).resolve())
        Y.config = types.SimpleNamespace(CACHE=root); print(a, "calibration", belief[a], flush=True)
        for s in SPLITS[3:]:
            Y.run(s, W, metric, lambda v, a=a: float(1 / (1 + np.exp(-(belief[a][0] * v + belief[a][1])))), False)
        Y.config = real
    cache.save_json((cache.load_json(STORE / "belief.json") if (STORE / "belief.json").exists() else {}) | belief, STORE / "belief.json")


def score(metric):
    """U and CHAIR_i on cocodev of the system with every Check. CPU -> eye_curve_system.json"""
    import eye_law as L
    import eye_system as Y
    ev, R = L.ev(), {}; raw = {r["id"]: r["draft"] for s in SPLITS[3:] for r in cache.load_json(Y.P / f"A_{s}_lcr4.json")}; man = {i: coco.row(i) for i in raw}; B = np.random.default_rng(415).integers(0, len(raw), (2000, len(raw))); truth = {i: metric.ground_truth(m["objects"], m["captions"]) for i, m in man.items()}
    for a in (*ARMS, *SEEDS):
        if not (STORE / f"out_{a}/sys_{SPLITS[-1]}.json").exists():
            continue
        Y.OUT = STORE / f"out_{a}"; C = {k: {i: t for s in SPLITS[3:] for i, t in Y.captions(s)[k].items()} for k in ("system", "words")}; D = {i: v for s in SPLITS[3:] for i, v in cache.load_json(Y.OUT / f"sys_{s}.json")["doubted"].items()}; m = ev(C["system"], raw, man, metric); u = L.C.utility(m); t = m.sum(0); R[a] = dict(U=[round(float(u.mean()), 2), *np.quantile(u[B].mean(1), [.025, .975]).round(2).tolist()], U_words_only=round(float(L.C.utility(ev(C["words"], raw, man, metric)).mean()), 2), doubted=len(D), doubted_wrong=sum(v["word"] not in truth[i] for i, v in D.items()), CHAIR_i=round(float(100 * t[2] / t[1]), 2), CIDEr=round(float(m[:, 0].mean()), 4)); print(a, R[a])
    cache.save_json(R, config.ROOT / "explore/learned/eye_curve_system.json")


def read(metric):
    rows = []
    for s in SPLITS:
        for src in ("", "-git") if "dev" in s else ("",):
            Z = {}
            for a in (*ARMS, *SEEDS):
                f = config.CACHE / f"learned/tag_{s}.npz" if a == "all" else STORE / f"{a}_{s}.npz"
                if f.exists():
                    z = np.load(f); nm = list(map(str, z["names"])); Z[a] = {str(i): x for i, x in zip(z["ids"], z["logits"])}
            for r in cache.load_json(config.CACHE / "pipeline" / f"A_{s}{src}_lcr4.json"):
                m = coco.row(r["id"]); truth = metric.ground_truth(m["objects"], m["captions"])
                rows += [(r["id"], "git" if src else s[:7], o not in truth, {a: float(z[r["id"]][nm.index(o)]) for a, z in Z.items()}) for o in sorted(set(metric.mentions(r["draft"])) - {"orange"})]
    R = {}
    auc = lambda x, y: float(((x[y][:, None] < x[~y][None]).mean() + .5 * (x[y][:, None] == x[~y][None]).mean()))
    for g, f in (("cocofit beam", lambda r: r[1] == "cocofit"), ("cocodev beam", lambda r: r[1] == "cocodev"), ("cocodev git", lambda r: r[1] == "git"), ("all", lambda r: True)):
        q = [r for r in rows if f(r)]; y = np.array([r[2] for r in q]); u, k = np.unique([r[0] for r in q], return_inverse=True); at = [np.flatnonzero(k == j) for j in range(len(u))]; rng = np.random.default_rng(415); H = [np.concatenate([at[j] for j in rng.integers(0, len(u), len(u))]) for _ in range(300)]; X = {a: np.array([r[3][a] for r in q]) for a in q[0][3]}; R[g] = dict(claims=len(q), wrong=int(y.sum()))
        for a, x in X.items():
            o = np.argsort(x); hit = np.cumsum(y[o]); half = int(np.searchsorted(hit, y.sum() / 2)) + 1; R[g][a] = dict(auroc=round(auc(x, y), 4), ci95=np.quantile([auc(x[h], y[h]) for h in H], [.025, .975]).round(4).tolist(), precision_at_half_recall=round(float(hit[half - 1] / half), 3))
        print(g, R[g])
    cache.save_json(R, config.ROOT / "explore/learned/eye_curve.json")


if __name__ == "__main__":
    coco.register(); STORE.mkdir(parents=True, exist_ok=True); M = chair.Chair.load(coco.ROOT / "chair_synonyms.txt")
    if sys.argv[1] == "train":
        train(sys.argv[2:])
    elif sys.argv[1] == "seeds":                                            # the same system with the other seeds
        system(M, SEEDS)
    else:
        [dict(zero=zero, owl=owl, read=read, system=system, score=score)[a](M) for a in sys.argv[1:]]
