"""GPU: closer-look readouts and edited captions for every draft claim that LCR-S may touch and COCO can judge.

    python explore/zoom/coco_probe.py --split cocofit0 ... cocodev1 [--limit 40]
Writes explore/zoom/out/zoom_<split>.json = {image id: {class: {view/readout: value, area, overlap, zoom, text: {cut, re_look, re_ctrl, re_det, in_look, in_ctrl, in_det}}}};
finished splits are skipped, and a killed split resumes from its part file.
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

from lcr_coco import claim_class, coco_metric, register
import inplace
from rewrite import prefix, regenerate, token_ids
from zoom import OUT, P, Vocabulary, cache, claims, config, data, np, probe, subtract, torch

MARGIN, SHIFT, REWRITE = 1.2, .08, ("look", "ctrl", "det")


def values(d, voc):
    out = dict(area=d["area"], overlap=d["overlap"], zoom=d["zoom"])
    for k, x in d["lp"].items():
        out[k] = float(x[0]); out[k + "/share"] = float(voc.share(x[0], x[1:], d["token"]))
    return out


def eligible(row, sig, metric):
    return [c for c in row["claims"] if subtract.eligible(c, sig) and c["rec_att"].get("regions") and claim_class(metric, c["word"])]


def texts(cap, items, states, seqs=12):
    """The cut, the three free rewrites and the three minimal ones (inplace.py) of each claim. items: [(row, claim, image, full states)], states: [{view: crop states}]."""
    out, by_len, slots, slot_len = [{} for _ in items], {}, {}, {}
    cast = lambda: torch.autocast(cap.dev.type, torch.float16, enabled=cap.dev.type == "cuda")
    for n, (row, c, _, emb) in enumerate(items):
        out[n]["cut"] = subtract.subtract(row["draft"], c["cls"], lambda t: subtract.fluency(cap, emb, t))
        pre = prefix(row["draft"], c["cls"])
        size = len(token_ids(cap, pre)); ws = claims.words(row["draft"]); slots[n] = inplace.slot(ws, c["cls"])
        for v in REWRITE:
            if v in states[n]:
                by_len.setdefault(size, []).append((n, v, pre))
            else:
                out[n]["re_" + v] = " ".join(claims.words(row["draft"]))        # no such box: nothing is rewritten
            out[n]["in_" + v] = out[n]["cut"]                       # stays the cut wherever no replacement is possible
            if v in states[n] and slots[n]:
                left = ws[:slots[n][0]]; slot_len.setdefault(len(token_ids(cap, left)), []).append((n, v, left))
    for q in by_len.values():
        for s in range(0, len(q), seqs):
            part = q[s:s + seqs]; embs = torch.stack([torch.cat([items[n][3], states[n][v]]) for n, v, _ in part])
            with cast():
                made = regenerate(cap, embs, [p for *_, p in part])
            for (n, v, _), t in zip(part, made):
                out[n]["re_" + v] = t
    for q in slot_len.values():
        for s in range(0, len(q), max(seqs * 3 // 5, 1)):          # five beams instead of three
            part = q[s:s + max(seqs * 3 // 5, 1)]; embs = torch.stack([torch.cat([items[n][3], states[n][v]]) for n, v, _ in part])
            with cast():
                made = inplace.beams(cap, embs, [left for *_, left in part])
            for (n, v, _), e, b in zip(part, embs, made):
                row, c = items[n][:2]
                out[n]["in_" + v] = inplace.choose(row["draft"], c["cls"], out[n]["cut"], b, lambda t: subtract.fluency(cap, e, t))
    return out


def run(cap, voc, rows, sig, metric, features, bs, group=16, part_file=None):
    """features(image id) -> full-image states."""
    out = {r["id"]: {} for r in rows}; todo = [(r, c) for r in rows for c in eligible(r, sig[r["id"]], metric)]; t0 = time.time()
    if part_file and part_file.exists():
        for line in part_file.read_text().splitlines():
            try:
                i, k, v = json.loads(line)
            except json.JSONDecodeError:                           # the last line of a killed run
                break
            out[i][k] = v
        todo = [(r, c) for r, c in todo if c["cls"] not in out[r["id"]]]
        part_file.write_text("".join(json.dumps([i, k, v]) + "\n" for i, q in out.items() for k, v in q.items()))
    with ThreadPoolExecutor(4) as ex:
        for s in range(0, len(todo), group):
            part = todo[s:s + group]; ids = list(dict.fromkeys(r["id"] for r, _ in part))
            im = dict(zip(ids, ex.map(data.load_image, ids))); emb = {i: features(i) for i in ids}
            items = [(r, c, im[r["id"]], emb[r["id"]]) for r, c in part]; states = []
            made = probe(cap, voc, items, MARGIN, whole=True, bs=bs, keep=states); written = texts(cap, items, states); lines = []
            for d, t in zip(made, written):
                out[d["id"]][d["cls"]] = dict(values(d, voc), text=t); lines.append(json.dumps([d["id"], d["cls"], out[d["id"]][d["cls"]]]) + "\n")
            if part_file:
                with open(part_file, "a") as f:
                    f.writelines(lines)
            if s % (group * 20) == 0:
                print(s + len(part), "/", len(todo), "claims", f"{(time.time() - t0) / 60:.1f} min", flush=True)
    gap = [abs(v["full/draft"] - sig[i][c]["lp"]) for i, q in out.items() for c, v in q.items()]
    if gap and np.median(gap) > SHIFT:                             # scripts/21 read the same number from the same features
        raise ValueError(f"full-image log-probabilities differ from scripts/21: median {np.median(gap):.3f}")
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", nargs="+", required=True); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bs", type=int, default=32); a = ap.parse_args()
    if any(not s.startswith(("cocofit", "cocodev")) for s in a.split):
        ap.error("only cocofit and cocodev; test is never read here")
    register(); OUT.mkdir(exist_ok=True); metric = coco_metric()
    todo = [s for s in a.split if a.limit or not (OUT / f"zoom_{s}.json").exists()]
    if not todo:
        return
    from lcr.captioner import Captioner
    cap = Captioner(decoder_weights=str(config.CACHE / "ckpt" / "decoder_A.pt")); voc = Vocabulary(cap)
    for split in todo:
        rows, sig = cache.load_json(P / f"A_{split}_lcr4.json"), cache.load_json(P / f"A_{split}_lcr4_capsig.json"); mm = cache.open_blip(split)
        states = lambda i: torch.from_numpy(np.array(mm[data.parse_id(i)[1]])).float().to(cap.dev)
        out = run(cap, voc, rows[:a.limit or None], sig, metric, states, a.bs, part_file=None if a.limit else OUT / f"zoom_{split}.part")
        path = OUT / f"zoom_{split}{'_smoke' if a.limit else ''}.json"; tmp = path.with_suffix(".tmp"); cache.save_json(out, tmp); tmp.rename(path); (OUT / f"zoom_{split}.part").unlink(missing_ok=True)
        print(split, sum(map(len, out.values())), "claims ->", path, flush=True)


if __name__ == "__main__":
    main()
