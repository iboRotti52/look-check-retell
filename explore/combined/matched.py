"""The untrained rewrite with exactly CEM+'s prefix and crop, for wrong or doubted claims (protocol, "Tekrar"). One small model job.

    python explore/combined/matched.py --split fit dev git      # -> explore/combined/out/matched_<split>.json
"""
import argparse
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import ladder as L  # noqa: E402
import zoomed as Z  # noqa: E402
from lcr import cache, coco, config, data  # noqa: E402


@torch.no_grad()
def main():
    from lcr.captioner import Captioner
    ap = argparse.ArgumentParser(); ap.add_argument("--split", nargs="+", default=["fit", "dev", "git"]); ap.add_argument("--bs", type=int, default=16); a = ap.parse_args(); coco.register()
    cap = Captioner(decoder_weights=str(config.CACHE / "ckpt" / "decoder_A.pt"))
    for split in a.split:
        T, p = L.claims_and_p(split); want = {(t["id"], t["cls"]) for t, q in zip(T, p) if q < .5 or not t["right"]}; rows = {}
        for name in L.names(split):
            rows.update({r["id"]: r for r in cache.load_json(Z.P / f"A_{name}_lcr4.json")})

        def fetch(i):
            f = coco.IMAGES / coco.row(i)["file"]
            if not f.exists():
                f.write_bytes(urllib.request.urlopen("http://images.cocodataset.org/val2014/" + f.name, timeout=60).read())
        with ThreadPoolExecutor(12) as ex:
            list(ex.map(fetch, {i for i, _ in want}))
        out, by = {}, {}
        for i, c in sorted(want):
            claim = next(x for x in rows[i]["claims"] if x["cls"] == c)
            ids = [cap.bos, *cap.tok(" ".join(Z.locked(rows[i]["draft"], c)).replace("tshirt", "t - shirt"), add_special_tokens=False)["input_ids"]]; by.setdefault(len(ids), []).append((i, claim, ids))
        for q in by.values():
            for s in range(0, len(q), a.bs):
                part = q[s:s + a.bs]; ims = [data.load_image(i) for i, *_ in part]
                look = [Z.crop(im, Z.square(Z.boxes(rows[i], c, im.size, Z.MARGIN)[0]["look"], im.size, Z.MARGIN)) for (i, c, _), im in zip(part, ims)]
                emb = torch.cat([Z.encode(cap, ims), Z.encode(cap, look)], 1)
                for (i, c, _), t in zip(part, Z.finish(cap, emb, [x[2] for x in part])):
                    out.setdefault(i, {})[c["cls"]] = dict(re_look=t)
        for name in L.names(split):
            stem = name.replace("-git", ""); cache.save_json({i: v for i, v in out.items() if i.startswith(stem + "_")}, HERE / "out" / f"matched_{name}.json")
        print(split, len(want), "claims", flush=True)


if __name__ == "__main__":
    main()
