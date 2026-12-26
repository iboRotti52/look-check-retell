"""The frozen system on data it has never seen (docs/RETELL_S4_PROTOKOL.md, "Dondurulacak sistem"). CPU, after zoomed.py and per_claim.py.

    python explore/combined/final.py coco            # 5,000 Karpathy test images -> results/lcr_final_coco.json
    python explore/combined/final.py flickr --split test|validation   # -> results/lcr_final_flickr_<split>.json
    python explore/combined/final.py coco --dry      # cocodev files, checks shapes and prints no score
One run per target: an existing result file is never replaced.
"""
import argparse
import json
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; E = HERE.parent
sys.path[:0] = [str(HERE), str(E / "learned"), str(E / "second_look"), str(E / "evidence"), str(HERE.parents[1]), str(HERE.parents[1] / "scripts")]
import dev as V  # noqa: E402
import gatekeeper as K  # noqa: E402
import human_gate as hg  # noqa: E402
from compare import cascade, utility, worst  # noqa: E402
from lcr import cache, chair, claims, coco, config, data, metrics, trust  # noqa: E402
from lcr.region_evidence import GROUP  # noqa: E402

P, STEPS, PRIMARY = config.CACHE / "pipeline", ("re_look", "cut", "retell"), "LCR-2"


def load(splits, metric):
    """Rows, claims with gate features (no label is read here) and the texts of every executor."""
    rows, T, texts = [], [], {}
    for s in splits:
        before = len(T); side = f"A_{s}_lcr4"
        part = cache.load_json(P / f"A_{s}_lcr4.json"); sig = cache.load_json(P / f"{side}_capsig.json")
        share = {i: v["sample"] for i, v in cache.load_json(P / f"{side}_cons.json").items()}; vqa = cache.load_json(P / f"A_{s}_lcr4_vqaword.json")
        for i, q in cache.load_json(HERE / "out" / f"zoomed_{s}.json").items():
            for c, v in q.items():
                texts[i, c] = dict(v)
        extra = HERE / "out" / f"named_{s}.json"                          # the naming executor, only for claims the clean gate doubts
        for i, q in (cache.load_json(extra) if extra.exists() else {}).items():
            for c, v in q.items():
                texts[i, c].update(v)
        told = HERE / "out" / f"retell_{s}.json"
        for key, v in (cache.load_json(told) if told.exists() else {}).items():      # retell.py, doubted claims only; main() insists on it
            i, c = key.split("|"); texts.setdefault((i, c), {}).update(v)
        for r in part:
            for c in r["claims"]:
                v = hg.values(c, sig[r["id"]], share[r["id"]]); o = None if v is None else hg.coco_object(r["draft"], c, metric)
                if o is not None and (r["id"], c["cls"]) in texts:
                    T.append(dict(v, id=r["id"], cls=c["cls"], group=GROUP[c["cls"]], obj=o, vqa=vqa[r["id"]][c["cls"]]))
        K.add_learned(T[before:], s); rows += part
    return rows, T, texts


def named_rows(rows, T, texts, gate):
    """The thing at Look's place named by the detector, and the same with a name from elsewhere (protocol, "Adlandıran Retell")."""
    from named import apply
    drafts = {r["id"]: r["draft"] for r in rows}; todo = worst(T, K.p_right(gate, T)); out = {}
    for tag in ("named", "named_ctrl"):
        out[f"LCR-clean@{tag}"] = drafts | {i: apply(drafts[i], T[j]["cls"], texts[i, T[j]["cls"]], texts[i, T[j]["cls"]].get("cut"), tag) for i, j in todo.items()}
    return out


def eye_rows(splits, drafts):
    """The primary system and its controls, written by learned/{eye,verb}_system.py from the same drafts."""
    import lcr_rows as Y
    D = [cache.load_json(HERE / "out" / f"sys_{s}.json") for s in splits]
    if {i for d in D for i in d["judged"]} != set(drafts):
        raise SystemExit("sys_<split>.json was written for other drafts")
    chain = lambda s, V: {a: Y.actions(c, V) for a, c in Y.Y.captions(s).items()}; R = [chain(s, cache.load_json(Y.Y.OUT / f"verb_{s}.json")) for s in splits];      # this superseded scorer keeps the system of its day; the test is scored by learned/exam.py
    print("without a place from Look:", sum(v["box"] is None for d in D for v in d["doubted"].values()), "of", sum(len(d["doubted"]) for d in D))
    return {PRIMARY + ("" if a == "system" else f"@{a}"): {i: t for r in R for i, t in r[a].items()} for a in R[0]}


def check_draws(T, gate):
    """The gate was fitted on shares over gate["samples"] draws; shares over 10 draws are all tenths."""
    x = 10 * np.array([t["share"] for t in T])
    if gate.get("samples", 10) != 10 and np.abs(x - x.round()).max() < 1e-6:
        raise SystemExit(f"the sample shares come from 10 draws, the gate needs {gate['samples']}: run scripts/32 --samples {gate['samples']}")


def systems(rows, T, texts, gate):
    """LCR (untrained rewrite at Look's crop), its controls and the CEM+ executor; the same claims, budget and fallback everywhere."""
    drafts = {r["id"]: r["draft"] for r in rows}
    p = K.p_right(gate, T); todo = worst(T, p)
    run = lambda chosen, steps: drafts | {i: cascade(drafts[i], T[j]["cls"], texts[i, T[j]["cls"]], steps) for i, j in chosen.items()}
    out = {"LCR": run(todo, STEPS), "LCR@ctrl": run(todo, ("re_ctrl", "cut", "retell")), "LCR@noretell": run(todo, STEPS[:2]), "LCR@cut": run(todo, ("cut",)), "LCR@cem": run(todo, ("plus_look", "cut", "retell")), "LCR@cem_ctrl": run(todo, ("plus_ctrl", "cut", "retell")), "LCR@lp": run(V.lowest(T, len(todo)), STEPS)}
    complete(texts, [(i, T[j]["cls"]) for i, j in todo.items()])
    changed = [i for i in sorted(todo) if out["LCR@noretell"][i] != drafts[i]]; rng = np.random.default_rng(config.SEED); pool, used, twin = {}, set(), dict(drafts)
    for j in rng.permutation(len(T)):
        pool.setdefault(T[j]["group"], []).append(int(j))
    for i in changed:
        queue = pool.get(T[todo[i]]["group"], [])
        while queue:
            j = queue.pop(); k = T[j]["id"]; new = cascade(drafts[k], T[j]["cls"], texts[k, T[j]["cls"]], STEPS[:2])          # the twin of @noretell: other claims have no retelling
            if k not in used and new != drafts[k]:
                twin[k] = new; used.add(k); break
    for tag in ("retell", "retell_ev", "tlc", "likely"):                                    # whole captions chosen from the same 50 draws, without the smaller edits
        out[f"LCR@{tag}"] = drafts | {i: texts[i, T[j]["cls"]].get(tag) or drafts[i] for i, j in todo.items()}
    return drafts, out | {"LCR@rand": twin}, todo, p


CODE = ("lcr/*.py", "explore/combined/{final,compare,dev,zoomed,ladder,h1b,law,named,named_test,final_gate,retell,gatekeeper}.py", "explore/learned/{claim_features,draws,apply,tagger,seeing,seeing_edits,eye_system,eye_law,spelling,verb_system,lcr_rows,wordeye}.py", "explore/roots/eylem_sayi/{words,verbs,signals,sheets,rivaleye}.py", "explore/combined/offlist_extract.py", "explore/zoom/zoom.py", "explore/cem/per_claim.py", "explore/second_look/{analyse,second_look}.py",
        "explore/evidence/{human_gate,t4_vqa_witness,common,signals}.py", "explore/external/drafts.py", "scripts/{_common,02_cache_features,06_train_retell,21_caption_signals,32_check_consistency,53_retell_eval,55_coco_chair,59_breakeven}.py",
        "colab/{run_final2,run_coco}.sh")
FILES = ("explore/combined/gate.json", "explore/combined/gate_clean.json", "explore/combined/gate_stack.json", "data/cache/learned/model.pt", "data/cache/learned/tagger.pt", "data/cache/learned/rival/tagger.pt", "data/cache/learned/rival/names.json", "explore/learned/seeing_belief.json", "explore/learned/lexicon.json", "explore/learned/eye_law_parameters.json", "explore/combined/naming_centre.json", "explore/combined/law_parameters.json", "results/lcr_check4_bundle.json", "results/confusion_table.json", "results/look_e3_selection.json", "results/look_e3_boxes_selection.json",
         "data/coco/karpathy_test.json", "data/coco/chair_synonyms.txt", "data/cache/owl/class_queries_single.npy", "data/cache/ckpt/decoder_A.pt", "data/cache/ckpt/retell_ours_cemplus_lcr4_A.pt", "data/cache/ckpt/retell_b0plus_s4c_lcr4_A.pt")


def frozen_files():
    """Everything that decides which claim is doubted, what is written and how it is scored."""
    out = list(FILES)
    for pattern in CODE:
        head, _, rest = pattern.partition("{"); names, _, tail = rest.partition("}")
        for one in ([head + n + tail for n in names.split(",")] if rest else [pattern]):
            found = sorted(str(f.relative_to(config.ROOT)) for f in config.ROOT.glob(one))
            if not found:
                raise SystemExit(f"missing: {one}")
            out += found
    return out


def digest():
    import hashlib
    return {f: hashlib.sha256((config.ROOT / f).read_bytes()).hexdigest() for f in frozen_files()}


def check_frozen(splits):
    """Test data is only read by exactly the files that were frozen."""
    if any(s.startswith("test") or s.startswith("coco") and not s.startswith("cocodev") for s in splits):
        now, then = digest(), cache.load_json(config.RESULTS / "retell_frozen.json").get("sha256", {})
        if bad := sorted(f for f in {*now, *then} if now.get(f) != then.get(f)):
            raise SystemExit("changed since the freeze: " + ", ".join(bad))


def complete(texts, claims, keys=("re_look", "cut", "retell")):
    """A doubted claim without one of its texts would look like "no better caption found"."""
    if bad := [c for c in claims if not set(keys) <= set(texts.get(c, {}))]:
        raise SystemExit(f"{len(bad)} doubted claims lack a text, e.g. {bad[0]}: {sorted(texts.get(bad[0], {}))}")


def check_told(splits):
    """Without its texts the last step would silently fall back to the draft."""
    if missing := [s for s in splits if not (HERE / "out" / f"retell_{s}.json").exists()]:
        raise SystemExit(f"run explore/combined/retell.py --split {' '.join(missing)} first")
    for part, script in (("sys", "eye_system"), ("verb", "verb_system")):
        if missing := [s for s in splits if not (HERE / "out" / f"{part}_{s}.json").exists()]:
            raise SystemExit(f"run explore/learned/{script}.py --stems {' '.join(missing)} first")


def share(x, keep, w):
    """Mean of x over the kept images with its bootstrap interval. -> [mean, low, high]"""
    return [float(x[keep].mean()), *np.quantile((w @ (x * keep)) / (w @ keep.astype(float)), [.025, .975]).tolist()]


def recall(m, d, w):
    """Change of the share of true COCO objects that are mentioned, in points."""
    f = lambda a, u: 100 * (u @ a[:, 5]) / (u @ a[:, 4]); one = np.ones(len(m))
    return [float(f(m, one) - f(d, one)), *np.quantile(f(m, w) - f(d, w), [.025, .975]).tolist()]


def freeze():
    """Once, before any test data: the hashes of the system and what is primary."""
    import datetime
    path = config.RESULTS / "retell_frozen.json"
    if path.exists():
        raise SystemExit(f"{path} exists: the method is already frozen")
    cache.save_json(dict(date=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), primary=PRIMARY,
                         recipe="draft -> words: from a word that is none on, the frozen captioner continues with real words only -> Check: P(object is in the image) of learned/tagger.py for every COCO object named, the least believed one if P < 0.5 -> Look: attention of the captioner on that word picks the region "
                                "-> Retell: the frozen captioner continues the locked prefix from the full image + that region enlarged; else phrase cut; else most probable of 50 own captions "
                                "-> Check again: the first of them whose objects are all believed and whose words are real, else the first that drops the word, else the draft -> captions without an object repair: a verb of a living subject with ?verb < 0.2 and a rival >= 0.5 of learned/rival/tagger.pt: the captioner writes on after the rival, if Check believes the result", protocol="docs/RETELL_S4_PROTOKOL.md", sha256=digest()), path)
    print("frozen", len(frozen_files()), "files")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("target", choices=["coco", "flickr", "freeze"]); ap.add_argument("--split", default="test"); ap.add_argument("--dry", action="store_true"); ap.add_argument("--rehearse", action="store_true", help="score cocodev, already read, with the test code")
    ap.add_argument("--drafts", help="another captioner's drafts on COCO dev, e.g. git (explore/external)")
    a = ap.parse_args()
    if a.target == "freeze":
        return freeze()
    coco.register(); gate = K.gate()
    splits = [f"{s}-{a.drafts}" for s in (V.SPLITS if a.target == "coco" else [a.split])] if a.drafts else list(V.SPLITS) if a.dry or a.rehearse else [f"coco{k}" for k in range(5)] if a.target == "coco" else [a.split]
    config.require_frozen(*splits); check_frozen(splits)
    path = config.RESULTS / (f"lcr_final_{a.target}.json" if a.target == "coco" else f"lcr_final_flickr_{a.split}.json")
    path = config.RESULTS / (f"lcr_external_{a.drafts}.json" if a.target == "coco" else f"lcr_final_flickr_{a.split}-{a.drafts}.json") if a.drafts else config.RESULTS / "lcr_final_rehearsal.json" if a.rehearse else path
    if path.exists():
        raise SystemExit(f"{path} exists: this data was already read once")
    check_told(splits)
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); rows, T, texts = load(splits, metric)
    if not a.dry:
        check_draws(T, gate)
    drafts, S, todo, p = systems(rows, T, texts, gate); S = {n.replace("LCR", "LCR-stack"): c for n, c in S.items()}
    for tag, g in (("LCR-clean", "clean"), ("LCR", "vqa")):                                     # without the learned Check; with the VQA witness, which saw COCO images
        S |= {n.replace("LCR", tag): c for n, c in systems(rows, T, texts, K.gate(g))[1].items()}
    S = eye_rows(splits, drafts) | S
    if any("named_as" in t for t in texts.values()):
        S |= named_rows(rows, T, texts, K.gate("clean"))
    N = len(drafts); print(N, "images,", len(T), "claims,", len(todo), "doubted; changed", {n: sum(c[i] != drafts[i] for i in drafts) for n, c in S.items()})
    if a.dry:
        return
    w = np.random.default_rng(415).multinomial(N, np.full(N, 1 / N), size=2000) / N; ci = lambda x: [float(v) for v in np.quantile(w @ x, [.025, .975])]
    E = [cache.load_json(HERE / "out" / f"sys_{s}.json") for s in splits]; word = {i: v["word"] for d in E for i, v in d["doubted"].items()}; judged = {i: [o for o, _ in q] for d in E for i, q in d["judged"].items()}
    out = dict(images=N, splits=splits, bundle_id=rows[0]["bundle_id"], primary=dict(system=PRIMARY, judged=sum(map(len, judged.values())), doubted=len(word)), old_gate=dict(system="LCR-stack", gate=gate["name"], claims=len(T), doubted=len(todo)), systems={})
    if a.target == "coco":
        ev = runpy.run_path(str(config.ROOT / "scripts" / "55_coco_chair.py"), run_name="coco_chair"); M = {i: coco.row(i) for i in drafts}
        truth = {i: metric.ground_truth(m["objects"], m["captions"]) for i, m in M.items()}
        out["primary"] |= dict(wrong=sum(o not in truth[i] for i, q in judged.items() for o in q), doubted_wrong=sum(o not in truth[i] for i, o in word.items())); out["old_gate"] |= dict(wrong=sum(t["obj"] not in truth[t["id"]] for t in T), doubted_wrong=sum(T[j]["obj"] not in truth[i] for i, j in todo.items()))
        per = {n: ev["score_captions"](c, drafts, M, metric) for n, c in {"draft": drafts, **S}.items()}; ch = lambda m, u: 100 * (u @ m[:, 2]) / (u @ m[:, 1])
        for n, m in per.items():
            s, d, dc = m.sum(0), utility(per[PRIMARY]) - utility(m), m[:, 0] - per["draft"][:, 0]
            only = 100 * (m[:, 7] - m[:, 8]); strata = dict(lvis_val=np.array([M[i]["in_lvis_val"] for i in drafts]), outside_vg=np.array([not M[i]["in_vg"] for i in drafts]))
            out["systems"][n] = dict(U=float(utility(m).mean()), U_ci95=ci(utility(m)), removals_only=[float(only.mean()), *ci(only)], recall_minus_draft=recall(m, per["draft"], w),
                                     strata={k: dict(images=int(g.sum()), U=share(utility(m), g, w)) for k, g in strata.items()}, changed=int(s[6]), removed=[int(s[7]), int(s[8])], added=[int(s[9]), int(s[10])],
                                     CHAIR_i=float(100 * s[2] / s[1]), CHAIR_s=float(100 * m[:, 3].mean()), CIDEr=float(m[:, 0].mean()), recall=float(100 * s[5] / s[4]),
                                     CIDEr_minus_draft=[float(dc.mean()), *ci(dc)], primary_U_minus_this=[float(d.mean()), *ci(d)],
                                     CHAIR_i_minus_draft=[float(ch(m, np.ones(N)) - ch(per["draft"], np.ones(N))), *np.quantile(ch(m, w) - ch(per["draft"], w), [.025, .975]).tolist()])
    else:                                                             # no object labels here: caption quality only, objects go to the blind judge
        refs = {i: data.references(i) for i in drafts}
        for n, c in {"draft": drafts, **S}.items():
            out["systems"][n] = dict(metrics.caption_scores(c, refs), changed=sum(c[i] != drafts[i] for i in drafts))
    if a.target == "coco" and "LCR-clean@named" in per:
        d = utility(per["LCR-clean@named"]) - utility(per["LCR-clean@named_ctrl"]); out["look_through_naming"] = [float(d.mean()), *ci(d)]; print("Look through naming", out["look_through_naming"])
    for n, r in out["systems"].items():
        print(n, json.dumps(r))
    cache.save_json(dict(drafts=drafts, **S), P / f"{path.stem}_captions.json")       # first: a crash must not block a re-run
    cache.save_json(out, path)


if __name__ == "__main__":
    main()
