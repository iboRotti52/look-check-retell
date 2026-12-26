"""Rewrites of the claims between the two thresholds, 0.5 and a/(a+b) (protocol, "Eşiği kazanç kuralından çıkarmak"), for n1, n2 and GIT drafts -> out/slice_<fit|dev>.json

    python explore/combined/threshold_write.py jobs             # CPU, needs the stored records -> out/slice_jobs.json
    python explore/combined/threshold_write.py write            # GPU, about 150 claims, needs only the jobs file
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE)]
import retell as R  # noqa: E402
import law  # noqa: E402
from lcr import cache, chair, coco, config, data  # noqa: E402

N = law.N


def slice_of(T, p, lo, hi):
    """{image: claim}: the most doubted claim of an image, if lo <= P < hi. An image with P < 0.5 is already edited."""
    low = {}
    for j, t in enumerate(T):
        if t["id"] not in low or p[j] < p[low[t["id"]]]:
            low[t["id"]] = j
    return {i: j for i, j in low.items() if lo <= p[j] < hi}


def edge():
    K = cache.load_json(HERE / "law_parameters.json"); return K["a"] / (K["a"] + K["b"])


def prepare(split):
    from human_gate import coco_object
    coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); gate = cache.load_json(HERE / "gate_clean.json"); jobs, own, shares = [], {}, {}
    for s in law.shards(split):
        own |= {r["id"]: r["draft"] for r in cache.load_json(R.P / f"A_{s}_lcr4.json")}; f = R.P / f"A_{s}_lcr4_cons100.json"
        shares |= {i: {c: sum(map(int, h[:50])) / 50 for c, h in v["hits"].items()} for i, v in cache.load_json(f).items()} if f.exists() else {i: v["sample"] for i, v in cache.load_json(N.DRAWS50 / f"A_{s}_lcr4_cons.json").items()}
    for src in ("n1", "n2") if split == "fit" else ("git", "n1", "n2"):
        T, p, rows = law.doubts_fit(src, metric) if split == "fit" else law.doubts(src, metric, gate); todo = slice_of(T, np.asarray(p), .5, edge()); print(src, len(todo), "claims", flush=True)
        jobs += [dict(key=f"{src}|{i}|{T[j]['cls']}", id=i, row=dict(rows[i], claims=[x for x in rows[i]["claims"] if x["cls"] == T[j]["cls"]][:1]), cls=T[j]["cls"], word=coco_object(rows[i]["draft"], dict(cls=T[j]["cls"]), metric), own=own[i], share=shares[i]) for i, j in todo.items()]
    return jobs


def edits(jobs, gate, tag=""):
    """The three edits of every job, in order. A job carries all that is needed: record, class, COCO object, our own draft and the shares of the image."""
    import torch
    import zoomed as Z
    from lcr import subtract
    T, out = R.Teller(), []; cap = T.cap
    for n, q in enumerate(jobs):
        r, c, i = q["row"], q["cls"], q["id"]; im = data.load_image(i); full = Z.encode(cap, [im]); z = Z.encode(cap, [Z.crop(im, Z.square(Z.boxes(r, r["claims"][0], im.size, Z.MARGIN)[0]["look"], im.size, Z.MARGIN))])
        ids = [cap.bos, *cap.tok(" ".join(Z.locked(r["draft"], c)).replace("tshirt", "t - shirt"), add_special_tokens=False)["input_ids"]]; lp, claims = T.pool(i, q["own"], q["share"])
        out.append(dict(re_look=Z.finish(cap, torch.cat([full, z], 1), [ids])[0], cut=subtract.subtract(r["draft"], c, lambda t: subtract.fluency(cap, full.float(), t)), retell=R.choose(sorted(lp), claims, R.C.words(r["draft"]), q["word"], T.said, lp, gate)["retell"]))
        if n % 20 == 0:
            print(tag, n, "/", len(jobs), flush=True)
    return out


def write():
    coco.register(); gate = cache.load_json(HERE / "gate_clean.json")
    for split, jobs in cache.load_json(R.OUT / "slice_jobs.json").items():
        cache.save_json({q["key"]: e for q, e in zip(jobs, edits(jobs, gate, split))}, R.OUT / f"slice_{split}.json")


if __name__ == "__main__":
    write() if sys.argv[1] == "write" else cache.save_json({s: prepare(s) for s in ("fit", "dev")}, R.OUT / "slice_jobs.json")
