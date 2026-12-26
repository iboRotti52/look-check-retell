"""The learned Check on new drafts (protocol, "Öğrenilmiş Check"). GPU. -> data/cache/pipeline/A_<stem>_lcr4_learned.json: {image: {class: logit}}

    python explore/learned/apply.py --stems coco0 test-git coco0-n1 ...
The score is one input of explore/combined/gate_stack.json; it was trained on COCO train2014 only (train.py).
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE), str(HERE.parent / "zoom"), str(HERE.parent / "evidence"), str(ROOT), str(ROOT / "scripts")]
from lcr import cache, coco, config, data  # noqa: E402

P, MODEL, VARIANT = config.CACHE / "pipeline", config.CACHE / "learned" / "model.pt", "all"


def blocks_of(rows, queries):
    """The three inputs exactly as train.load builds them."""
    r = np.stack([x["region"] for x in rows]).astype(np.float32); q = queries[[x["query"] for x in rows]].astype(np.float32); h = np.stack([x["hidden"] for x in rows]).astype(np.float32); return dict(scalars=np.array([x["scalars"] for x in rows], np.float32), hidden=h.reshape(len(h), -1), region=np.c_[r, q, r * q])


def score(X, model=None, variant=VARIANT):
    """Logit of P(right) for every row of X, on the CPU."""
    m = (model or torch.load(MODEL, map_location="cpu", weights_only=True))[variant]; assert m["best"][0] == "linear"; z = []
    for b in m["blocks"]:
        mu, sd, V, s = m["reduce"][b]; u = (torch.tensor(X[b]) - mu) / sd; z.append(u if V is None else u @ V / s)
    z = torch.cat(z, 1); return torch.stack([z @ w["weight"][0] + w["bias"][0] for w in m["models"]]).mean(0).numpy()


def main():
    from claim_features import Extractor
    from zoom import encode
    ap = argparse.ArgumentParser(); ap.add_argument("--stems", nargs="+", required=True); ap.add_argument("--bs", type=int, default=8); a = ap.parse_args(); config.require_frozen(*(s.split("-")[0] for s in a.stems)); coco.register(); X = Extractor(); model = torch.load(MODEL, map_location="cpu", weights_only=True)
    base = {}
    for s in a.stems:
        base.setdefault(s.split("-")[0], []).append(s)
    for split, stems in base.items():                                     # all drafts of one image share its embeddings
        stems = [s for s in stems if not (P / f"A_{s}_lcr4_learned.json").exists()]; D = {s: {r["id"]: r["draft"] for r in cache.load_json(P / f"A_{s}_lcr4.json")} for s in stems}; share = {i: v["sample"] for i, v in cache.load_json(P / f"A_{split}_lcr4_cons.json").items()}; X.rows = []
        ids = sorted(set().union(*D.values())) if D else []
        with ThreadPoolExecutor(8) as ex, torch.no_grad():
            for b in range(0, len(ids), a.bs):
                part = ids[b:b + a.bs]; ims = list(ex.map(data.load_image, part)); emb, props = encode(X.cap, ims).float(), X.det.proposals(ims)
                for n, i in enumerate(part):
                    X.claims(i, {s: d[i] for s, d in D.items() if i in d}, emb[n:n + 1], props[n], share[i], set())
                if b % (50 * a.bs) == 0:
                    print(split, b, "/", len(ids), len(X.rows), flush=True)
        if not stems:
            continue
        z = score(blocks_of(X.rows, X.checker.queries), model); out = {s: {i: {} for i in D[s]} for s in stems}
        for r, v in zip(X.rows, z):
            out[r["source"]][r["id"]][r["cls"]] = float(v)
        for s in stems:
            cache.save_json(out[s], P / f"A_{s}_lcr4_learned.json"); print(s, sum(map(len, out[s].values())), "claims", flush=True)


if __name__ == "__main__":
    main()
