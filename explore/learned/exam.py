"""The one final evaluation (protocol, "Sade final"). CPU, after colab/run_exam.sh has written the captions.

    python explore/learned/exam.py freeze                  # once, before any test data: hashes of everything that decides a caption or a score
    python explore/learned/exam.py coco [--rehearse]       # 5,000 Karpathy test images -> results/lcr_exam_coco.json; --rehearse: cocodev, already read
    python explore/learned/exam.py flickr --split test | test-git | validation      # caption scores and the texts for the blind judge
An existing result is never replaced.
Rows: B0 the drafts; B0+ the same training as Retell without evidence; retell the trained evidence pathway of the proposal (CEM+); LCR the system; LCR@... its controls (lcr_rows.py).
"""
import argparse
import ast
import datetime
import hashlib
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
P, PRIMARY, AGAINST = ROOT / "data/cache/pipeline", "LCR", "LCR@words"; TEST_1 = f"U({PRIMARY}) - U({AGAINST}) > 0: 95% bootstrap interval over the 5,000 COCO test images"; TRAINED = {"B0+": "b0plus_s4c_lcr4", "retell": "ours_cemplus_lcr4"}; TEST, DEV = [f"coco{k}" for k in range(5)], ["cocodev0", "cocodev1"]
FOLDERS = [ROOT / f"explore/{d}" for d in ("learned", "roots/eylem_sayi", "combined", "zoom", "cem", "evidence", "second_look", "external", "flickr/check")]
RUN = [f"explore/learned/{f}.py" for f in ("exam", "eye_system", "verb_system", "lcr_rows", "one_repair", "person_word", "rider_word", "number_word", "home_eye", "own_data", "eye_law", "tagger", "final_judge", "final_read", "judge_distinct", "exam_judge", "witness_system", "exam_witness")] + ["explore/roots/eylem_sayi/rivaleye.py", "explore/external/drafts.py"]
CODE = ["lcr/*.py", *(f"scripts/{s}.py" for s in ("_common", "00_download", "02_cache_features", "06_train_retell", "21_caption_signals", "53_retell_eval", "55_coco_chair", "59_breakeven")), "colab/run_exam.sh", "colab/run_exam_setup.sh", "colab/run_coco.sh", "colab/run_retell_s4.sh", "explore/learned/astra_judge.sh", "explore/learned/JUDGE.md", "explore/learned/FAULTS.md"]
FILES = ["explore/learned/say_idf.json", "explore/learned/own_data_belief.json", "data/cache/learned/own/things.pt", "data/cache/learned/own/people.pt", "data/cache/learned/tagger.pt", "data/cache/learned/rival/tagger.pt", "data/cache/learned/rival/names.json", "explore/learned/seeing_belief.json", "explore/learned/lexicon.json", "explore/learned/eye_law_parameters.json", "results/lcr_check4_bundle.json", "results/confusion_table.json", "results/look_e3_selection.json",
         "results/look_e3_boxes_selection.json", "data/coco/karpathy_test.json", "data/coco/chair_synonyms.txt", "data/cache/owl/class_queries_single.npy", "data/cache/ckpt/decoder_A.pt", *(f"data/cache/ckpt/retell_{n}_A.pt" for n in TRAINED.values())]


def imports(f, inside):
    for n in ast.walk(ast.parse(f.read_text())) if inside else ast.parse(f.read_text()).body:
        if isinstance(n, ast.Import):
            yield from (a.name.split(".")[0] for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
            yield n.module.split(".")[0]


def frozen_files():
    """The scripts that run, every project module they load, the package, the weights and the lists."""
    todo, seen = [ROOT / f for f in RUN], set()
    while todo:
        f = todo.pop()
        if f not in seen:
            seen.add(f); todo += [d / f"{m}.py" for m in set(imports(f, str(f.relative_to(ROOT)) in RUN)) for d in FOLDERS if (d / f"{m}.py").exists()]
    return sorted({str(f.relative_to(ROOT)) for f in seen} | {str(f.relative_to(ROOT)) for c in CODE for f in ROOT.glob(c)} | set(FILES))


def digest():
    return {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in frozen_files()}


def check_frozen():
    """Test data is only read by exactly the files that were frozen."""
    from lcr import cache, config
    now, then = digest(), cache.load_json(config.RESULTS / "retell_frozen.json")["sha256"]
    if bad := sorted(f for f in {*now, *then} if now.get(f) != then.get(f)):
        raise SystemExit("changed since the freeze: " + ", ".join(bad))


def freeze():
    from lcr import cache, config
    path = config.RESULTS / "retell_frozen.json"
    if path.exists():
        raise SystemExit(f"{path} exists: the method is already frozen")
    cache.save_json(dict(date=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), primary=TEST_1, protocol="docs/RETELL_S4_PROTOKOL.md", sha256=digest(),
                         recipe="draft (BLIP, half A) -> Check doubts a word that is none, a COCO object it names if P(object in the image) of learned/tagger.py < 0.5, or a verb of a living subject with ?verb < 0.2 while a rival has >= 0.5 (learned/rival) -> Retell, once: for a word or an object, the captioner's 50 own captions and, for an object, its caption continued from the draft with the region enlarged that its attention on that word picks (Look); of those whose objects and verbs are all believed and whose words are real, the one with the largest log(fit to the picture by the word eye + .05) + log-probability, else the draft (one_repair.py); for an action alone, the captioner writes on after the rival verb, if Check believes the result (verb_system.py) -> in a caption without a doubted word or object that names one person: man, woman, boy or girl with less than 0.2 of what people write among these four, while another has at least 0.5, gives way to that word, pronouns included (person_word.py); in a caption without a doubted word or object, a word that needs a skateboard, snowboard, skis, surfboard, motorcycle or bicycle whose P < 0.5 gives way to the word for another of these with P >= 0.5 (rider_word.py) -> on Flickr8k only, where the first eye doubts no word or object: an eye taught by nothing but Flickr8k's training captions (learned/own) is asked the same about objects and persons; the repair is the same, and both eyes must believe every object of the new caption (home_eye.py) -> a phrase said twice in a row (X and X) is said once -> last, in a caption that was not told again, \"two\" of people, animals or known things becomes \"three\" or \"several\" if the word eye finds three, several or group more often written here than two (number_word.py)",
                         main_system="T, the plain chain: draft (BLIP, half A) -> Check: the frozen witness Qwen3-VL-8B-Instruct, never tuned here, reads the caption with the picture; it doubts if P(No) > P(Yes) that every detail is right, and its smallest correction names the word -> Look: the place that the captioner's attention gives for that word -> Retell: the captioner writes on from that word with the enlarged place, and its 50 own captions; of those that the witness believes (P(Yes) > P(No)) the one the captioner finds most probable, else the draft (witness_system.py)", primary_2="U(T) - U(T@plain) > 0: 97.5% bootstrap interval over the 5,000 COCO test images; the first primary is read at 97.5% too"), path); print("frozen", len(digest()), "files")


def collect(splits):
    """{row: {image: caption}}; drafts first."""
    import lcr_rows
    from lcr import cache
    drafts = {r["id"]: r["draft"] for s in splits for r in cache.load_json(P / f"A_{s}_lcr4.json")}; S = {}
    for s in splits:
        for a, c in lcr_rows.rows(s).items():
            S.setdefault(PRIMARY if a == "system" else f"{PRIMARY}@{a}", {}).update(c)
        if not s.startswith("coco"):                                            # Flickr8k: Check taught by Flickr8k alone
            import own_data
            S.setdefault(f"{PRIMARY}@own_data", {}).update(own_data.rows(s))
    for n, name in TRAINED.items():
        if any("-" in s for s in splits):                                      # another captioner's drafts have no trained pathway
            continue
        files = [P / (f"coco_eval_{s}_{name}.json" if s.startswith("coco") else f"retell_eval_{s}_{name}.json") for s in splits]
        if missing := [f.name for f in files if not f.exists()]:
            raise SystemExit(f"{n} is missing: {missing}")                       # a table without a row would look complete
        S[n] = {i: t for f in files for i, t in cache.load_json(f)["captions"].items()}
    for n, c in S.items():
        assert set(c) == set(drafts), n
    return dict(B0=drafts, **S)


def coco_scores(S):
    from compare import utility
    from lcr import chair, coco
    metric, ev = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"), runpy.run_path(str(ROOT / "scripts/55_coco_chair.py"), run_name="coco_chair")["score_captions"]; base = S["B0"]; M = {i: coco.row(i) for i in base}; m = {n: ev(c, base, M, metric) for n, c in S.items()}; N = len(base)
    w = np.vstack([np.ones(N), np.random.default_rng(415).multinomial(N, np.full(N, 1 / N), 2000)]) / N; band = lambda x: [round(float(x[0]), 4), *np.quantile(x[1:], [.025, .975]).round(4).tolist()]; mean = lambda x: band(w @ x); rate = lambda a, i, j: 100 * (w @ a[:, i]) / (w @ a[:, j]); R = {}
    for n, x in m.items():
        s = x.sum(0); R[n] = dict(U=mean(utility(x)), CHAIR_i=band(rate(x, 2, 1)), CHAIR_s=round(float(100 * x[:, 3].mean()), 3), recall=band(rate(x, 5, 4)), CIDEr=round(float(x[:, 0].mean()), 4), changed=int(s[6]), removed=[int(s[7]), int(s[8])], added=[int(s[9]), int(s[10])], LCR_U_minus_this=mean(utility(m[PRIMARY]) - utility(x)), LCR_CIDEr_minus_this=mean(m[PRIMARY][:, 0] - x[:, 0]), LCR_CHAIR_i_drop_percent=band(100 * (1 - rate(m[PRIMARY], 2, 1) / rate(x, 2, 1))))
    return R


def verdict(R):
    """The registered primary test (protocol, 25 Dec 09:38) and, as secondary, the older and easier one."""
    q = lambda n: dict(difference=R[n]["LCR_U_minus_this"], holds=R[n]["LCR_U_minus_this"][1] > 0); return dict(primary=dict(test=TEST_1, **q(AGAINST)), secondary=dict(test=f"U({PRIMARY}) - U(B0) > 0", **q("B0")))


def main():
    from lcr import cache, coco, config, data, metrics
    ap = argparse.ArgumentParser(); ap.add_argument("target", choices=["freeze", "coco", "flickr"]); ap.add_argument("--split", default="test"); ap.add_argument("--rehearse", action="store_true"); a = ap.parse_args()
    if a.target == "freeze":
        return freeze()
    coco.register(); splits = [a.split] if a.target == "flickr" else DEV if a.rehearse else TEST; config.require_frozen(*splits); test = not a.rehearse and not a.split.startswith("validation")
    if test:
        check_frozen()
    if (config.RESULTS / "thresholds.json").exists():
        raise SystemExit("results/thresholds.json would silently change the trained rows")
    path = config.RESULTS / (f"lcr_exam_flickr_{a.split}.json" if a.target == "flickr" else "lcr_exam_rehearsal.json" if a.rehearse else "lcr_exam_coco.json")
    if path.exists():
        raise SystemExit(f"{path} exists: this data was already read once")
    S = collect(splits); parts = {s: [cache.load_json(HERE.parent / "combined/out" / f"{k}_{s}.json") for k in ("sys", "verb")] for s in splits}; count = dict(images=len(S["B0"]), broken_words=sum(len(p[0]["spelt"]) for p in parts.values()), objects_judged=sum(len(q) for p in parts.values() for q in p[0]["judged"].values()), objects_doubted=sum(len(p[0]["doubted"]) for p in parts.values()), without_place=sum(v["box"] is None for p in parts.values() for v in p[0]["doubted"].values()), actions_doubted=sum(len(p[1]) for p in parts.values()))
    V = {}
    if a.target == "coco":
        R = coco_scores(S); V = verdict(R)
    else:
        refs = {i: data.references(i) for i in S["B0"]}; R = {n: dict(metrics.caption_scores(c, refs), changed=sum(c[i] != S["B0"][i] for i in c)) for n, c in S.items()}
    for n, r in R.items():
        print(n, r)
    cache.save_json(S, P / f"{path.stem}_captions.json"); cache.save_json(dict(splits=splits, counts=count, **V, systems=R), path); print(count); [print(k.upper(), v) for k, v in V.items()]      # captions first: a crash must not block a re-run


if __name__ == "__main__":
    sys.path[:0] = [str(HERE), str(HERE.parent / "combined"), str(ROOT), str(ROOT / "scripts")]; main()
