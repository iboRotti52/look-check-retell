"""At which error rate does editing start to pay? (docs/RETELL_S4_PROTOKOL.md, "Başabaş deneyi")

    python scripts/59_breakeven.py records      # GPU: nucleus drafts n1, n2 on COCO dev, then Look + Check + signals
    python scripts/59_breakeven.py run          # GPU: the same three arms on beam, n1 and n2 drafts
    python scripts/59_breakeven.py score        # CPU: error rate, hit and false-alarm rate, U, prediction -> results/breakeven_dev.json

Every arm only touches claims whose word COCO can judge. S-s4: Check contradicts it. S-lp: the same number of claims, those
the captioner itself found least likely. rand: the operator of S-s4 on random claims. Finished files are skipped.
"""
import argparse
import runpy
import sys

import numpy as np
import torch

import _common  # noqa: F401
from lcr import cache, chair, claims, coco, config, data, subtract
from lcr.region_evidence import RegionChecker

sys.path.insert(0, str(config.ROOT / "explore" / "evidence"))
from human_gate import coco_object  # noqa: E402

P, SPLITS = config.CACHE / "pipeline", ("cocodev0", "cocodev1")
SOURCES = dict(beam=None, n1=dict(top_p=.9, temperature=1.0), n2=dict(top_p=.95, temperature=1.3))      # fixed before any result
ARMS = ("S-s4", "S-lp", "rand")
stem = lambda split, src: f"A_{split}{'' if src == 'beam' else '-' + src}_lcr4"
out_path = lambda split, src, arm: P / f"breakeven_{split}_{src}_{arm}.json"


def captioner():
    from lcr.captioner import Captioner
    return Captioner(decoder_weights=str(config.CACHE / "ckpt" / "decoder_A.pt"))


def records(splits=SPLITS):
    from lcr import pipeline
    cap, todo = captioner(), []
    for split in splits:
        ids, mm = data.ids(split), cache.open_blip(split)
        for src, kw in SOURCES.items():
            if kw is None or (P / f"{stem(split, src)}_capsig.json").exists():
                continue
            todo.append(stem(split, src))
            if (P / f"{stem(split, src)}.json").exists():
                continue
            text = {}
            for s in range(0, len(ids), 32):
                chunk = ids[s:s + 32]
                emb = torch.from_numpy(np.stack([np.array(mm[data.parse_id(i)[1]]) for i in chunk])).float().to(cap.dev)
                torch.manual_seed(config.SEED + s); torch.cuda.manual_seed_all(config.SEED + s)
                text.update(zip(chunk, cap.decode(cap.generate(emb, do_sample=True, num_beams=1, **kw))))
            rows = [r for r, _ in pipeline.run_lcr(cap, ids, texts_by_id=text)]
            assert [r["id"] for r in rows] == list(ids)
            cache.save_json(rows, P / f"{stem(split, src)}.json")
            print(split, src, len(rows), "records;", rows[0]["draft"], flush=True)
    del cap
    if todo:
        argv, sys.argv = sys.argv, ["21", "--stems", *todo]
        try:
            runpy.run_path(str(config.ROOT / "scripts" / "21_caption_signals.py"), run_name="__main__")
        finally:
            sys.argv = argv


def judgeable(rows, sigs, metric):
    """[(row, claim)] that LCR-S may edit and COCO can judge."""
    return [(r, c) for r in rows for c in r["claims"] if subtract.eligible(c, sigs[r["id"]]) and coco_object(r["draft"], c, metric)]


def flags(rows, sigs, metric):
    """{arm: {image: [claims]}}: S-s4, and as many claims with the lowest word log-probability."""
    pool = judgeable(rows, sigs, metric)
    s4 = [(r, c) for r, c in pool if c["rec_att"]["action"] in ("replace", "remove")]
    low = sorted(pool, key=lambda x: sigs[x[0]["id"]][x[1]["cls"]]["lp"])[:len(s4)]
    out = {}
    for arm, chosen in (("S-s4", s4), ("S-lp", low)):
        out[arm] = {r["id"]: [] for r in rows}
        for r, c in chosen:
            out[arm][r["id"]].append(c)
    return out, pool


def run():
    metric, cap, bundle = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"), captioner(), RegionChecker.load().bundle["id"]
    for src in SOURCES:
        rows, sigs = [], {}
        for split in SPLITS:
            rows += cache.load_json(P / f"{stem(split, src)}.json"); sigs.update(cache.load_json(P / f"{stem(split, src)}_capsig.json"))
        if all(out_path(s, src, arm).exists() for s in SPLITS for arm in ARMS):
            continue
        assert {r["bundle_id"] for r in rows} == {bundle}
        bad, pool = flags(rows, sigs, metric)
        mm, memo = {s: cache.open_blip(s) for s in SPLITS}, {}

        def scorer(iid):
            def score(texts):
                if any((iid, t) not in memo for t in texts):
                    sp, k = data.parse_id(iid)
                    emb = torch.from_numpy(np.array(mm[sp][k])).float().to(cap.dev)
                    memo.update({(iid, t): v for t, v in zip(texts, subtract.fluency(cap, emb, texts))})
                return np.array([memo[iid, t] for t in texts])
            return score

        caps = {arm: {r["id"]: subtract.edit(r, bad[arm][r["id"]], scorer(r["id"])) for r in rows} for arm in bad}
        only = {r["id"]: dict(r, claims=[c for q, c in pool if q is r]) for r in rows if any(q is r for q, _ in pool)}
        changed = {r["id"] for r in rows if caps["S-s4"][r["id"]] != r["draft"]}
        twin = subtract.random_twin(list(only.values()), sigs, bad["S-s4"], changed, np.random.default_rng(config.SEED), scorer)
        caps["rand"] = {r["id"]: twin.get(r["id"], r["draft"]) for r in rows}
        for split in SPLITS:
            for arm, c in caps.items():
                cache.save_json(dict(system=arm, source=src, captions={i: t for i, t in c.items() if data.parse_id(i)[0] == split},
                                     bundle_id=bundle), out_path(split, src, arm))
        print(src, {arm: sum(c[r["id"]] != r["draft"] for r in rows) for arm, c in caps.items()}, flush=True)


def rates(table, flagged):
    """table: columns image, wrong; flagged: bool per claim. -> error rate, hit rate, false-alarm rate."""
    w = table[:, 1].astype(bool)
    return dict(pi=float(w.mean()), tpr=float(flagged[w].mean()), fpr=float(flagged[~w].mean()), claims=len(w), wrong=int(w.sum()),
                flagged=int(flagged.sum()), flagged_wrong=int((flagged & w).sum()))


def predicted_u(pi, claims_per_image, tpr, fpr, executed):
    """Expected U per 100 images if hit rate, false-alarm rate and the share of flags that can be cut stay as measured on beam drafts."""
    return 100 * claims_per_image * executed * (pi * tpr - (1 - pi) * fpr)


def break_even(tpr, fpr):
    return fpr / (fpr + tpr) if fpr + tpr else float("nan")


def score():
    ev = runpy.run_path(str(config.ROOT / "scripts" / "55_coco_chair.py"), run_name="coco_chair")
    utility = runpy.run_path(str(config.ROOT / "scripts" / "58_select_retell.py"), run_name="select")["utility"]
    metric, out = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"), {}
    n = sum(len(data.ids(s)) for s in SPLITS)
    w = np.random.default_rng(config.SEED).multinomial(n, np.full(n, 1 / n), size=2000) / n
    ci = lambda x: [float(v) for v in np.quantile(w @ x, [.025, .975])]
    for src in SOURCES:
        rows, sigs = [], {}
        for split in SPLITS:
            rows += cache.load_json(P / f"{stem(split, src)}.json"); sigs.update(cache.load_json(P / f"{stem(split, src)}_capsig.json"))
        truth = {r["id"]: metric.ground_truth(coco.row(r["id"])["objects"], coco.row(r["id"])["captions"]) for r in rows}
        draft, manifest = {r["id"]: r["draft"] for r in rows}, {r["id"]: coco.row(r["id"]) for r in rows}
        bad, pool = flags(rows, sigs, metric)
        table = np.array([[k, coco_object(r["draft"], c, metric) not in truth[r["id"]]] for k, (r, c) in enumerate(pool)])
        base = ev["score_captions"](draft, draft, manifest, metric)
        out[src] = dict(images=n, chair_i=float(100 * base[:, 2].sum() / base[:, 1].sum()), CIDEr=float(base[:, 0].mean()), arms={})
        u = {}
        for arm in ARMS:
            caps = {}
            for split in SPLITS:
                caps.update(cache.load_json(out_path(split, src, arm))["captions"])
            m = ev["score_captions"](caps, draft, manifest, metric)
            u[arm] = utility(m)
            row = dict(U=float(u[arm].mean()), ci95=ci(u[arm]), changed=int(m[:, 6].sum()), removed=[int(m[:, 7].sum()), int(m[:, 8].sum())],
                       CIDEr=float(m[:, 0].mean()))
            if arm in bad:
                hit = np.array([any(c is x for x in bad[arm][r["id"]]) for r, c in pool])
                row |= rates(table, hit); row["executed"] = float(sum(row["removed"]) / max(hit.sum(), 1))
            out[src]["arms"][arm] = row
        d = u["S-s4"] - u["S-lp"]
        out[src]["s4_minus_lp"] = dict(diff=float(d.mean()), ci95=ci(d))
        for arm in ("S-s4", "S-lp"):
            b, r = out["beam"]["arms"][arm], out[src]["arms"][arm]
            r["predicted_U_from_beam"] = predicted_u(r["pi"], r["claims"] / n, b["tpr"], b["fpr"], b["executed"])
            r["break_even_pi"] = break_even(r["tpr"], r["fpr"])
        print(f"{src}: CHAIR_i {out[src]['chair_i']:.1f} CIDEr {out[src]['CIDEr']:.3f}")
        for arm, r in out[src]["arms"].items():
            print(f"   {arm:5s} U {r['U']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] removed {r['removed'][0]}h/{r['removed'][1]}r"
                  + (f" pi {r['pi']:.3f} TPR {r['tpr']:.2f} FPR {r['fpr']:.3f} break-even {r['break_even_pi']:.3f} predicted U {r['predicted_U_from_beam']:+.2f}"
                     if "pi" in r else ""))
        print(f"   S-s4 minus S-lp {out[src]['s4_minus_lp']}")
    cache.save_json(out, config.RESULTS / "breakeven_dev.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["records", "run", "score"])
    ap.add_argument("--split", nargs="+", default=list(SPLITS), help="records only: also cocofit shards, as extra labelled claims for the gate")
    a = ap.parse_args(); config.require_frozen(*a.split); coco.register()
    records(a.split) if a.stage == "records" else dict(run=run, score=score)[a.stage]()
