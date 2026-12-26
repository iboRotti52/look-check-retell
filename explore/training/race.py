"""Editor against LCR-S on the same flagged claims, COCO dev, human object labels (PLAN.md). CPU.

    python explore/training/race.py [--tag s416]    # reads coco_eval_cocodev*_*.json, out/fluency.json, out/judge_*.json

Object labels and U come from scripts/55 (CHAIR truth). Writes out/race.json and out/pairs_blind.csv + pairs_key.json.
"""
import argparse
import csv
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lcr import cache, claims, coco, config  # noqa: E402
from lcr.metrics import auroc  # noqa: E402

norm = lambda t: " ".join(claims.words(t))
CIDER, REM_H, REM_R, ADD_H, ADD_R = 0, 7, 8, 9, 10           # columns of scripts/55


def utility(m):
    """U per image: (hallucinated - real) objects removed minus (hallucinated - real) added, times 100."""
    return 100 * ((m[:, REM_H] - m[:, REM_R]) - (m[:, ADD_H] - m[:, ADD_R]))


def boot(x, seed=config.SEED, n=2000):
    """Mean of per-image values with a paired image bootstrap interval."""
    x = np.asarray(x, float)
    if not len(x):
        return dict(mean=None, ci95=None, n=0)
    w = np.random.default_rng(seed).multinomial(len(x), np.full(len(x), 1 / len(x)), size=n) / len(x)
    return dict(mean=float(x.mean()), ci95=[float(v) for v in np.quantile(w @ x, [.025, .975])], n=len(x))


def compare(a, b, caps, per, ids, fluent):
    """a minus b: utility and CIDEr on all images; fluency where both edited and the sentences differ. An edit is never
    held against an untouched draft: which images only one of them edited is coverage, counted apart."""
    x, y = caps[a], caps[b]
    ed = lambda c, i: norm(c[i]) != norm(caps["B0"][i])
    differ = [i for i in ids if norm(x[i]) != norm(y[i]) and ed(x, i) and ed(y, i)]
    out = dict(both_edited=sum(ed(x, i) and ed(y, i) for i in ids), only_first=sum(ed(x, i) and not ed(y, i) for i in ids),
               only_second=sum(ed(y, i) and not ed(x, i) for i in ids), differing=len(differ), U=boot(utility(per[a]) - utility(per[b])), CIDEr=boot(per[a][:, CIDER] - per[b][:, CIDER]))
    if fluent:
        for j, (k, sign) in enumerate((("cola", 1), ("gpt2", -1))):          # both: higher = more natural
            out[k] = boot([sign * (fluent[norm(x[i])][j] - fluent[norm(y[i])][j]) for i in differ])
        from fluency import lint
        out["lint"] = boot([len(lint(y[i])) - len(lint(x[i])) for i in differ])
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    coco.register()
    ev = runpy.run_path(str(config.ROOT / "scripts" / "55_coco_chair.py"), run_name="coco_chair")
    splits = ["cocodev0", "cocodev1"]
    ids, caps, skipped, _ = ev["collect"](splits)
    sfx = f"_{a.tag}" if a.tag else ""
    caps = {s.removesuffix(sfx) if sfx else s: c for s, c in caps.items()
            if s == "B0" or s.startswith("S-") or (s[:2] in ("E-", "D-", "N-") and (not sfx or s.endswith(sfx)))}
    metric, rows = ev["chair"].Chair.load(ev["source"]("chair_synonyms.txt")), {i: coco.row(i) for i in ids}
    per = {s: ev["score_captions"](c, caps["B0"], rows, metric) for s, c in caps.items()}
    table = {}
    for s, m in per.items():
        table[s] = dict(U=boot(utility(m)), CIDEr=float(m[:, CIDER].mean()), changed=int(m[:, 6].sum()),
                        **{k: int(m[:, j].sum()) for k, j in (("removed_hallucinated", REM_H), ("removed_real", REM_R),
                                                               ("added_hallucinated", ADD_H), ("added_real", ADD_R))})
        print(f"{s:20s} U {table[s]['U']['mean']:+.2f} CIDEr {table[s]['CIDEr']:.3f} changed {table[s]['changed']:4d} removed "
              f"{table[s]['removed_hallucinated']}h/{table[s]['removed_real']}r added {table[s]['added_hallucinated']}h/{table[s]['added_real']}r")
    f, chk = HERE / "out" / "fluency.json", HERE / "out" / "fluency_check.json"
    fluent, check = (cache.load_json(f), cache.load_json(chk)) if f.exists() else (None, None)
    pairs = [("E" + g, x + g) for g in ("-bel", "-arb", "-s4", "-s4bel", "-share") for x in "SDN"]
    pairs += [("E-arb+rep", "S-arb+rep"), ("E-bel+ask", "E-bel"), ("E-s4+ask", "E-s4")]
    pairs += [(s, s + "@rand") for s in caps if s + "@rand" in caps]
    out = dict(primary="E-bel minus S-bel", fluency_check=check, not_scored=skipped, systems=table, pairs={})
    for x, y in pairs:
        if x in caps and y in caps:
            out["pairs"][f"{x} - {y}"] = r = compare(x, y, caps, per, ids, fluent)
            print(f"{x} - {y}:", {k: (v if isinstance(v, int) else v["mean"] if v["n"] == 0 else f"{v['mean']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]")
                                  for k, v in r.items()})
    ver = out["pairs"].get("E-bel - S-bel")
    if ver and check:
        use = next((k for k in ("cola", "gpt2") if check[k] >= .75), None)
        out["verdict"] = dict(measure=use, editor_wins=None if use is None or not ver[use]["n"] else
                              bool(ver["U"]["mean"] >= 0 and ver["CIDEr"]["mean"] >= 0 and ver[use]["ci95"][0] > 0),
                              note="None: no valid fluency measure or no differing pair; the blind reading decides")
        print("VERDICT", out["verdict"])
    judged, lab, sc = [HERE / "out" / f"judge_{s}{sfx}.json" for s in splits], [], []
    if all(j.exists() for j in judged):
        for q in (q for j in judged for q in cache.load_json(j)):
            named = metric.mentions(q["cls"])                          # only classes COCO annotates
            if len(named) == 1:
                lab.append(named[0] in metric.ground_truth(rows[q["id"]]["objects"], rows[q["id"]]["captions"])); sc.append((q["id"], q["log_odds_right"]))
        y, s, img = np.array(lab), np.array([v for _, v in sc]), np.array([i for i, _ in sc])
        rng, uniq, bs = np.random.default_rng(config.SEED), np.unique(img), []
        where = {i: np.flatnonzero(img == i) for i in uniq}
        for _ in range(500):
            k = np.concatenate([where[i] for i in rng.choice(uniq, len(uniq))])
            bs.append(auroc(s[k][y[k]], s[k][~y[k]]))
        out["judge"] = dict(claims=len(y), wrong=int((~y).sum()), auroc=auroc(s[y], s[~y]),
                            ci95=[float(v) for v in np.nanquantile(bs, [.025, .975])])
        print("JUDGE", out["judge"])
    (HERE / "out").mkdir(exist_ok=True)
    cache.save_json(out, HERE / "out" / f"race{sfx}.json")
    if {"E-bel", "S-bel"} <= set(caps):
        rng, key = np.random.default_rng(config.SEED), []
        with open(HERE / "out" / f"pairs_blind{sfx}.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["n", "image", "draft", "A", "B", "more natural (A/B/=)", "broken (A/B/both/none)"])
            for n, i in enumerate(rng.permutation([i for i in ids if norm(caps["E-bel"][i]) != norm(caps["S-bel"][i])])):
                o = ["E-bel", "S-bel"] if rng.random() < .5 else ["S-bel", "E-bel"]
                w.writerow([n, i, norm(caps["B0"][i]), *(norm(caps[s][i]) for s in o), "", ""]); key.append(dict(n=n, id=str(i), A=o[0], B=o[1]))
        cache.save_json(key, HERE / "out" / f"pairs_key{sfx}.json")


if __name__ == "__main__":
    main()
