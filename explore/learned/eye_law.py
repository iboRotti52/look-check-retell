"""The gain rule for the system with the seeing Check (protocol, "Kazanç kuralı, yeni sistem"): U = 100 c [pi TPR a - (1 - pi) FPR b]. CPU.

    python explore/learned/eye_law.py parameters                       # cocofit -> eye_law_parameters.json, frozen before any test data
    python explore/learned/eye_law.py report --split dev | test        # after eye_system.py on the beam, git, n1 and n2 drafts -> eye_law_dev.json or results/lcr_eye_law_test.json
c: judged words per image, pi: share of wrong ones, TPR/FPR: share of wrong/right words that get edited, a/b: gain of editing a wrong word, loss of editing a right one. git takes the rates of beam: no other captioner is in cocofit.
`predicted` uses the error rate of the drafts, `label_free` only the eye's own beliefs.
"""
import argparse
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE), str(HERE.parent / "combined"), str(HERE.parent / "evidence"), str(HERE.parent / "second_look"), str(ROOT), str(ROOT / "scripts")]
import compare as C  # noqa: E402
import one_repair  # noqa: E402
from lcr import cache, chair, coco, config  # noqa: E402

OUT, P, SOURCES, TAIL = HERE.parent / "combined/out", config.CACHE / "pipeline", ("beam", "git", "n1", "n2"), dict(beam="", git="-git", n1="-n1", n2="-n2")
SHARDS = dict(fit=[f"cocofit{k}" for k in range(3)], dev=["cocodev0", "cocodev1"], test=[f"coco{k}" for k in range(5)])


def ev():
    return runpy.run_path(str(ROOT / "scripts/55_coco_chair.py"), run_name="coco_chair")["score_captions"]


def load(split, src, metric):
    """(captions after the word step, judged words {image: [(object, P)]}, repaired captions, doubted words, truth). The rule is about Check and Retell, so the word step is its starting point and the action step, which repairs no object, is left out."""
    S = [f"{s}{TAIL[src]}" for s in SHARDS[split] if split != "fit" or (OUT / f"sys_{s}{TAIL[src]}.json").exists()]; D = [cache.load_json(OUT / f"sys_{s}.json") for s in S]; drafts = {r["id"]: C.words(r["draft"]) for s in S for r in cache.load_json(P / f"A_{s}_lcr4.json")} | {i: C.words(t) for d in D for i, t in d["spelt"].items()}; J = {i: q for d in D for i, q in d["judged"].items()}; new = {i: t for s in S for i, t in one_repair.objects(s).items()}; word = {i: v["word"] for d in D for i, v in d["doubted"].items()}
    assert set(J) == set(drafts); return drafts, J, new, word, {i: metric.ground_truth(coco.row(i)["objects"], coco.row(i)["captions"]) for i in drafts}


def rates(J, word, truth):
    """The counts of the rule. An image gives at most one edited word."""
    wrong = {i: [o for o, _ in q if o not in truth[i]] for i, q in J.items()}; n = sum(len(q) for q in J.values()); w = sum(map(len, wrong.values())); hit = sum(o not in truth[i] for i, o in word.items()); return dict(images=len(J), claims=n, wrong=w, right=n - w, edited_wrong=hit, edited_right=len(word) - hit, c=n / len(J), pi=w / n, tpr=hit / w, fpr=(len(word) - hit) / (n - w))


def parameters():
    metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); score, won, lost, R = ev(), [], [], {}
    for src in ("beam", "n1", "n2"):
        drafts, J, new, word, truth = load("fit", src, metric); u = C.utility(score(new, {i: drafts[i] for i in new}, {i: coco.row(i) for i in new}, metric)) / 100; right = np.array([word[i] in truth[i] for i in new]); won += u[~right].tolist(); lost += (-u[right]).tolist(); R[src] = rates(J, word, truth) | dict(U=float(100 * u.sum() / len(drafts))); print(src, {k: round(v, 4) for k, v in R[src].items()})
    R["git"] = dict(R["beam"], note="rates of beam"); se = lambda x: float(np.std(x) / len(x) ** .5); K = dict(a=float(np.mean(won)), b=float(np.mean(lost)), a_se=se(won), b_se=se(lost), n=[len(won), len(lost)], constant_U=R["beam"]["U"], by_source=R); print({k: v for k, v in K.items() if k != "by_source"}); cache.save_json(K, HERE / "eye_law_parameters.json")


def report(split):
    dst = config.RESULTS / f"lcr_eye_law_{split}.json" if split == "test" else HERE / f"eye_law_{split}.json"
    if split == "test" and dst.exists():
        raise SystemExit(f"{dst} exists: this data was already read once")
    config.require_frozen(*SHARDS[split]); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); score, K, R = ev(), cache.load_json(HERE / "eye_law_parameters.json"), {}; r = np.random.default_rng(416); A, B = r.normal(K["a"], K["a_se"], 2000), r.normal(K["b"], K["b_se"], 2000)
    for src in SOURCES:
        drafts, J, new, word, truth = load(split, src, metric); k, k0, N = K["by_source"][src], rates(J, word, truth), len(drafts); m = score(drafts | new, drafts, {i: coco.row(i) for i in drafts}, metric); d = score(drafts, drafts, {i: coco.row(i) for i in drafts}, metric).sum(0); u, s = C.utility(m), m.sum(0); at = np.random.default_rng(415).integers(0, N, (2000, N)); boot = u[at].mean(1); I = list(drafts); per = lambda f: np.array([f(i) for i in I], float)
        rule = lambda a, b, tp, fp: 100 * k0["c"] * (k0["pi"] * tp * a - (1 - k0["pi"]) * fp * b); p = np.array([dict(J[i])[o] for i, o in word.items()]); free = lambda a, b: 100 * ((1 - p).sum() * a - p.sum() * b) / N; tp, fp = r.binomial(k["wrong"], k["tpr"], 2000) / k["wrong"], r.binomial(k["right"], k["fpr"], 2000) / k["right"]; band = lambda q: np.quantile(boot - q, [.025, .975]).round(3).tolist(); wrong, right = per(lambda i: sum(o not in truth[i] for o, _ in J[i]))[at].mean(1), per(lambda i: sum(o in truth[i] for o, _ in J[i]))[at].mean(1); doubt = per(lambda i: 1 - dict(J[i])[word[i]] if i in word else 0)[at].mean(1), per(lambda i: dict(J[i])[word[i]] if i in word else 0)[at].mean(1)      # the prediction is made anew for every resampled set of images
        R[src] = dict(k0, U=float(u.mean()), ci95=np.quantile(boot, [.025, .975]).round(3).tolist(), predicted=float(rule(K["a"], K["b"], k["tpr"], k["fpr"])), predicted_difference=band(100 * (wrong * tp * A - right * fp * B)), label_free=float(free(K["a"], K["b"])), label_free_difference=band(100 * (doubt[0] * A - doubt[1] * B)), same_source_U=K["by_source"][src]["U"] if "U" in K["by_source"][src] else K["constant_U"], removed=[int(s[7]), int(s[8])], added=[int(s[9]), int(s[10])], CHAIR_i=[float(100 * d[2] / d[1]), float(100 * s[2] / s[1])], CIDEr=[float(d[0] / N), float(s[0] / N)]); print(src, {a: round(b, 3) if isinstance(b, float) else b for a, b in R[src].items()})
    for key in ("predicted", "label_free"):
        mae = float(np.mean([abs(R[s]["U"] - R[s][key]) for s in SOURCES])); const = float(np.mean([abs(R[s]["U"] - K["constant_U"]) for s in SOURCES])); known = float(np.mean([abs(R[s]["U"] - R[s]["same_source_U"]) for s in SOURCES])); q = dict(mae_same_source=known, beats_same_source=mae < known, covers=sum(R[s][f"{key}_difference"][0] <= 0 <= R[s][f"{key}_difference"][1] for s in SOURCES), order=R["n2"]["U"] > R["n1"]["U"] > max(R["beam"]["U"], R["git"]["U"]) and R["n2"][key] > R["n1"][key] > max(R["beam"][key], R["git"][key]), mae=mae, mae_constant=const); R[f"reading {key}"] = dict(q, holds=bool(q["covers"] >= 3 and q["order"] and mae < known and mae < const / 2)); print(key, R[f"reading {key}"])
    cache.save_json(R, dst)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["parameters", "report"]); ap.add_argument("--split", default="dev", choices=["dev", "test"]); a = ap.parse_args(); coco.register(); parameters() if a.cmd == "parameters" else report(a.split)
