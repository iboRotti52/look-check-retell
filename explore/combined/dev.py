"""The one development reading of the combined system (protocol, "Birleşik sistemin dev okuması"). CPU.

    python explore/combined/dev.py            # -> coco_eval_cocodev?_LCR{,@rand,@lp,@ctrl}.json, explore/combined/dev_report.json
Needs gate.json (final_gate.py) and choice.json {"executor": name}. Refuses to run twice.
"""
import json
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; E = HERE.parent
sys.path[:0] = [str(HERE), str(E / "second_look"), str(E / "evidence"), str(HERE.parents[1]), str(HERE.parents[1] / "scripts")]
import human_gate as hg  # noqa: E402
from compare import CONTROLS, EXECUTORS, apply, utility, worst  # noqa: E402
from lcr import cache, chair, coco, config, trust  # noqa: E402
from lcr.region_evidence import GROUP  # noqa: E402

P, SPLITS = config.CACHE / "pipeline", ("cocodev0", "cocodev1")
CONTROL = dict(plus_look="plus_ctrl", re_look="re_ctrl", in_look="in_ctrl")


def claims_of(rows, sigs, shares, vqa, truth, metric):
    """Same claims and features as final_gate.py, without the second look (it is not in the gate)."""
    out = []
    for r in rows:
        for c in r["claims"]:
            v = hg.values(c, sigs[r["id"]], shares[r["id"]]); o = None if v is None else hg.coco_object(r["draft"], c, metric)
            if o is not None and (c["rec_att"].get("regions") or [{}])[0].get("box"):
                out.append(dict(v, id=r["id"], cls=c["cls"], group=GROUP[c["cls"]], right=o in truth[r["id"]], vqa=vqa.get(r["id"], {}).get(c["cls"], np.nan)))
    return out


def texts_for(split):
    out = {(i, c): dict(v["text"]) for i, q in cache.load_json(E / "zoom" / "out" / f"zoom_{split}.json").items() for c, v in q.items()}
    for i, q in cache.load_json(E / "cem" / "out" / f"ours_cemplus_lcr4_{split}.json").items():
        for c, v in q.items():
            out.setdefault((i, c), {}).update(cemplus=v["cem"], cemplus_prefix=v["cem_prefix"], cemplus_none=v["cem_none"])
    for i, q in cache.load_json(HERE / "out" / f"zoomed_{split}.json").items():
        for c, v in q.items():
            out.setdefault((i, c), {}).update(v)
    return out


def edit(drafts, T, todo, texts, key):
    out = dict(drafts)
    for i, j in todo.items():
        t = texts.get((i, T[j]["cls"]), {}); out[i] = apply(drafts[i], T[j]["cls"], t.get(key), t.get("cut"))
    return out


def random_twin(drafts, T, todo, texts, key, changed, rng):
    """As many changed captions, one random claim each, same vocabulary groups, same executor."""
    out, used, pool = dict(drafts), set(), {}
    for j in rng.permutation(len(T)):
        pool.setdefault(T[j]["group"], []).append(int(j))
    for i in sorted(changed):
        queue = pool.get(T[todo[i]]["group"], [])
        while queue:
            j = queue.pop(); k = T[j]["id"]
            if k in used:
                continue
            new = edit(drafts, T, {k: j}, texts, key)[k]
            if new != drafts[k]:
                out[k] = new; used.add(k); break
    return out


def lowest(T, n):
    """{image: claim}: the n images with the least likely word according to the captioner alone."""
    best = {}
    for j, t in enumerate(T):
        if t["id"] not in best or t["lp"] < T[best[t["id"]]]["lp"]:
            best[t["id"]] = j
    return dict(sorted(best.items(), key=lambda x: T[x[1]]["lp"])[:n])


def main():
    if (HERE / "dev_report.json").exists():
        raise SystemExit("dev was already read once")
    coco.register(); gate, key = cache.load_json(HERE / "gate.json"), {**EXECUTORS, **CONTROLS}[cache.load_json(HERE / "choice.json")["executor"]]
    ev = runpy.run_path(str(config.ROOT / "scripts" / "55_coco_chair.py"), run_name="coco_chair")
    metric, rows, sig, share, vqa, texts = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"), [], {}, {}, {}, {}
    for s in SPLITS:
        f = P / f"A_{s}_lcr4"; rows += cache.load_json(Path(f"{f}.json")); sig.update(cache.load_json(Path(f"{f}_capsig.json")))
        share.update({i: v["sample"] for i, v in cache.load_json(Path(f"{f}_cons.json")).items()}); vqa.update(cache.load_json(Path(f"{f}_vqaword.json"))); texts.update(texts_for(s))
    drafts, manifest = {r["id"]: r["draft"] for r in rows}, {r["id"]: coco.row(r["id"]) for r in rows}
    T = claims_of(rows, sig, share, vqa, {i: metric.ground_truth(m["objects"], m["captions"]) for i, m in manifest.items()}, metric)
    p = np.array([trust.p_supported(gate, [t[f] for f in gate["features"]]) for t in T]); todo = worst(T, p)
    systems = {"LCR": edit(drafts, T, todo, texts, key)}; changed = {i for i in drafts if systems["LCR"][i] != drafts[i]}
    systems["LCR@rand"] = random_twin(drafts, T, todo, texts, key, changed, np.random.default_rng(config.SEED))
    systems["LCR@lp"] = edit(drafts, T, lowest(T, len(todo)), texts, key)
    if key in CONTROL:
        systems["LCR@ctrl"] = edit(drafts, T, todo, texts, CONTROL[key])
    per = {n: ev["score_captions"](c, drafts, manifest, metric) for n, c in {"draft": drafts, **systems}.items()}
    N = len(drafts); w = np.random.default_rng(415).multinomial(N, np.full(N, 1 / N), size=2000) / N; ci = lambda x: [float(v) for v in np.quantile(w @ x, [.025, .975])]
    y = np.array([t["right"] for t in T]); out = dict(images=N, claims=len(T), wrong=int((~y).sum()), gate=gate["name"], executor=key, doubted=len(todo),
                                                       doubted_wrong=int(sum(not y[j] for j in todo.values())), systems={})
    chair_i = lambda m: 100 * (w @ m[:, 2]) / (w @ m[:, 1])
    for n, m in per.items():
        u, s = utility(m), m.sum(0); d, cd = utility(per["LCR"]) - u, chair_i(m) - chair_i(per["draft"])
        out["systems"][n] = dict(U=float(u.mean()), ci95=ci(u), changed=int(s[6]), removed=[int(s[7]), int(s[8])], added=[int(s[9]), int(s[10])], CIDEr=float(m[:, 0].mean()),
                                 CHAIR_i=float(100 * s[2] / s[1]), CHAIR_i_minus_draft=[float(100 * s[2] / s[1] - 100 * per["draft"][:, 2].sum() / per["draft"][:, 1].sum()), *np.quantile(cd, [.025, .975]).tolist()],
                                 LCR_minus_this=[float(d.mean()), *ci(d)])
        r = out["systems"][n]; print(f"{n:9s} U {r['U']:+.2f} {np.round(r['ci95'], 2)} removed {r['removed']} added {r['added']} changed {r['changed']} CIDEr {r['CIDEr']:.4f} CHAIR_i {r['CHAIR_i']:.2f} ({np.round(r['CHAIR_i_minus_draft'], 2)}) LCR minus this {np.round(r['LCR_minus_this'], 2)}")
    print({k: v for k, v in out.items() if k != "systems"})
    for n, c in systems.items():
        for s in SPLITS:
            cache.save_json(dict(system=n, captions={i: t for i, t in c.items() if i.startswith(s + "_")}, bundle_id=rows[0]["bundle_id"]), P / f"coco_eval_{s}_{n}.json")
    cache.save_json(out, HERE / "dev_report.json")
    cache.save_json([dict(id=i, cls=T[j]["cls"], p=float(p[j]), wrong=bool(~y[j]), draft=drafts[i], new=systems["LCR"][i]) for i, j in todo.items()], HERE / "dev_edits.json")


if __name__ == "__main__":
    main()
