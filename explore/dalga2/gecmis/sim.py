"""SigLIP 2 similarity of stored cocodev captions (the measure of explore/learned/sentence.py, untrained backbone).  -> tmp/sim.json, resumes.
    python sim.py jobs            # CPU: which captions, most needed first
    python sim.py run SECONDS     # Mac GPU, behind the model lock"""
import glob, json, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; J = lambda f: json.load(open(f)); T = HERE / "tmp"
def jobs():
    sys.path.insert(0, str(ROOT / "explore/genel/ilk_ilkeler")); from pool import load, norm
    import re
    O = {}; add = lambda i, *t: O.setdefault(i, {}).update({norm(x): 0 for x in t if x and norm(x)})
    S = load("cocodev0") | load("cocodev1"); K = J(ROOT / "output/judge/all_random/key.json")["items"]
    for k in K: add(k["id"], k["LCR"], k["B0"], *[S[k["id"]][s] for s in ("beam", "s1", "s2", "n1", "n2", "lcr") if s in S[k["id"]]])
    n0 = len(O); D = {}
    for s in ("cocodev0", "cocodev1", "cocodev0-git", "cocodev1-git"):
        for i, v in J(ROOT / f"explore/combined/out/sys_{s}.json")["doubted"].items(): D.setdefault(i, []).extend([*(v["pool"] or {}), *(v["lp"] or {}), *v["text"].values()])
    for i, t in D.items(): add(i, *t)
    n1 = len(O)
    for f in sorted(glob.glob(str(ROOT / "output/judge/*/key.json"))):
        q = J(f)
        if isinstance(q, dict) and "items" in q and (Path(f).parent / "labels.json").exists():
            for k in q["items"]:
                if isinstance(k, dict) and str(k.get("id", "")).startswith("cocodev") and k.get("printed") and "score" in json.dumps(next(iter(J(Path(f).parent / "labels.json").values()))): add(k["id"], *k["printed"].values())
    json.dump({i: list(t) for i, t in O.items()}, open(T / "sim_jobs.json", "w")); print(n0, "random,", n1 - n0, "more doubted,", len(O) - n1, "more judged pictures;", sum(map(len, O.values())), "captions")
def run(limit):
    import torch
    sys.path[:0] = [str(ROOT), str(ROOT / "explore/learned")]
    from transformers import AutoModel, AutoProcessor
    from lcr import coco, data
    from tagger import BACKBONE, REVISION
    coco.register(); Q = J(T / "sim_jobs.json"); out = J(T / "sim.json") if (T / "sim.json").exists() else {}; t0 = time.time(); dev = "mps"; m = AutoModel.from_pretrained(BACKBONE, revision=REVISION, dtype=torch.float16).to(dev).eval(); p = AutoProcessor.from_pretrained(BACKBONE, revision=REVISION); unit = lambda x: x.float() / x.float().norm(dim=-1, keepdim=True); get = lambda o: getattr(o, "pooler_output", o); print("loaded", round(time.time() - t0), "s", flush=True)
    todo = [i for i in Q if set(Q[i]) - set(out.get(i, {}))]
    with torch.no_grad():
        for n in range(0, len(todo), 8):
            if time.time() - t0 > limit: break
            b = todo[n:n + 8]; a = unit(get(m.get_image_features(pixel_values=p(images=[data.load_image(i) for i in b], return_tensors="pt")["pixel_values"].to(dev, torch.float16)))); X = [(k, t) for k, i in enumerate(b) for t in Q[i]]
            v = torch.cat([unit(get(m.get_text_features(input_ids=p(text=[t for _, t in X[c:c + 64]], padding="max_length", max_length=64, truncation=True, return_tensors="pt")["input_ids"].to(dev)))) for c in range(0, len(X), 64)])
            for (k, t), s in zip(X, (v * a[[k for k, _ in X]]).sum(1).tolist()): out.setdefault(b[k], {})[t] = round(s, 5)
            if n % 80 == 0: print(n, "/", len(todo), round(time.time() - t0), "s", flush=True); json.dump(out, open(T / "sim.json", "w"))
    json.dump(out, open(T / "sim.json", "w")); print("done", len(out), "pictures", round(time.time() - t0), "s")
if __name__ == "__main__": jobs() if sys.argv[1] == "jobs" else run(float(sys.argv[2]))
