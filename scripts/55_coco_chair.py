"""COCO CHAIR evaluation, hypothesis H1b (docs/RETELL_S4_PROTOKOL.md). Nothing is trained or fitted here.

    S=dev     # 2,000 Karpathy val images, method selection;  S=test: 5,000 Karpathy test images, once, frozen method
    python scripts/55_coco_chair.py prepare  --split $S             # manifest, synonym list, images (network, CPU)
    python scripts/55_coco_chair.py features --split $S --what blip owl         # GPU
    python scripts/55_coco_chair.py records  --split $S             # draft + Look + Check S4 (GPU)
    python scripts/55_coco_chair.py signals  --split $S             # scripts/21 on these drafts (GPU)
    python scripts/55_coco_chair.py guided   --split $S             # B0, B1, LCR-G, LCR-A, LCR-A+, LCR-R (GPU)
    python scripts/55_coco_chair.py trained  --split $S --names b0plus_s4c_lcr4 ours_s4c_lcr4     # GPU
    python scripts/55_coco_chair.py score    --split $S [--reference NAME ...]   # CPU -> results/coco_chair_dev_2000.json

On test, guided / trained / score refuse to run until results/retell_frozen.json exists; the other stages show no
result and may run earlier. Test results go to results/coco_chair_5000.json.
`--shards 0` restricts any stage to the first fixed-seed 1,000 images. Every stage works per 1,000-image shard and
skips finished shards, so an interrupted run resumes; different shards may run in parallel processes. Whole pipeline
on Colab: colab/run_coco.sh.

New methods: write data/cache/pipeline/coco_eval_<shard>_<system>.json, e.g. coco_eval_cocodev0_mine.json, with
{"system": "mine", "captions": {image id: caption}} for all images of the shard. `score` scores every such file.

Data: COCO 2014 Karpathy splits, both inside val2014. Ground truth for CHAIR is the union of the instance
annotations and all reference captions, as in Rohrbach et al. 2018 (lcr/chair.py).

HAVE THE FROZEN MODELS SEEN THESE IMAGES? In part, very likely. Absolute rates here are not clean-test numbers;
differences between systems share the same frozen models, but Check may still look better than on unseen images.
- BLIP. The paper (arXiv 2201.12086, 4.1 and 4.2) pre-trains on COCO and Visual Genome among others and fine-tunes
  captioning on COCO's Karpathy *train* split; the released configs/pretrain.yaml lists coco_karpathy_train.json
  and vg_caption.json. So Karpathy test is held out of the COCO part. But 2,138 of the 5,000 test images are also in
  Visual Genome (counted from `coco_id` in its image_data.json). ALBEF, whose data BLIP reuses, reports 100K VG images
  (arXiv 2107.07651, Table 8) out of 108,077, so some were left out; which ones is not documented.
- OWLv2 `base-patch16-ensemble` averages weights with a checkpoint fine-tuned on LVIS base (the official file is named
  owl2-b16-960-st-ngrams-curated-ft-lvisbase-ens-cold-weight-05, scenic owl_vit README), i.e. on human boxes on COCO
  images (arXiv 2306.09683, 4.1 and 4.6), and its annotator was trained on Objects365 and Visual Genome. LVIS v1
  validation holds 1,114 of the 5,000 test images; the other 3,886 may be in LVIS training.
- Dev. BLIP's coco_karpathy_train.json (113,287 images, 30,504 from val2014) shares no image with Karpathy val or test
  (checked by file name), so the dev images were not in its captioning data either. BLIP's train_caption.py does keep
  the epoch with the best CIDEr + BLEU-4 on Karpathy val. The Visual Genome and LVIS caveats hold for dev as well;
  `prepare` prints the counts.
`score` therefore repeats every table on the images outside Visual Genome, on those in LVIS validation, and on both.
"""
import argparse
import hashlib
import json
import re
import runpy
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import _common  # noqa: F401
from lcr import cache, chair, claims, coco, config, data, guided, trust

P = config.CACHE / "pipeline"
TRUST = config.RESULTS / "retell_trust.json"
CHAIR_COMMIT = "6e4d33c4bedf6dfcd24c61bf527f40714717be47"
# name -> (url, sha256); None: checked by the zip's own CRC when the member is read
SOURCES = {
    "chair_synonyms.txt": (f"https://raw.githubusercontent.com/LisaAnne/Hallucination/{CHAIR_COMMIT}/data/synonyms.txt",
                           "b685537b36fe21b791c87151b96a991ceb582edff19f3da204dcc7a7905502f2"),
    "coco_karpathy_test.json": ("https://storage.googleapis.com/sfr-vision-language-research/datasets/coco_karpathy_test.json",
                                "5b202a235ee2a4e13f82b984ef9293b8e2d34f9b1f92147bf8340580f20faf15"),
    "coco_karpathy_val.json": ("https://storage.googleapis.com/sfr-vision-language-research/datasets/coco_karpathy_val.json",
                               "51f6dcf544cc0d3bd7086b1cd5aa3dcc9a26fcc718e623099027a902da06a848"),
    "vg_image_data.json.zip": ("https://homes.cs.washington.edu/~ranjay/visualgenome/data/dataset/image_data.json.zip",
                               "b87a94918cb2ff4d952cf1dfeca0b9cf6cd6fd204c2f8704645653be1163681a"),
    "lvis_v1_val.json.zip": ("https://dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip", None),
    "annotations_trainval2014.zip": ("http://images.cocodataset.org/annotations/annotations_trainval2014.zip", None),
}
IMAGE_URL = "http://images.cocodataset.org/val2014/"
KARPATHY = dict(test="coco_karpathy_test.json", dev="coco_karpathy_val.json", fit="coco_karpathy_val.json")
FROZEN_ONLY = ("guided", "trained", "score")                # stages that show a result
# removed_/added_: distinct COCO objects the draft has and the output lacks / the reverse; zero for unchanged captions
COLUMNS = ("cider", "mentions", "hallucinated", "caption_hallucinates", "true_objects", "recalled", "changed",
           "removed_hallucinated", "removed_real", "added_hallucinated", "added_real")

records_path = lambda split: P / f"A_{split}_lcr4.json"
signals_path = lambda split: P / f"A_{split}_lcr4_capsig.json"
output_path = lambda split, system: P / f"coco_eval_{split}_{system}.json"


# --------------------------------------------------------------------------------------------------------- prepare
def download(url, path, sha256=None):
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    h = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
        while block := r.read(1 << 20):
            f.write(block); h.update(block)
        size = r.headers.get("Content-Length")
    if size and part.stat().st_size != int(size):
        raise IOError(f"{url}: incomplete download")
    if sha256 and h.hexdigest() != sha256:
        raise IOError(f"{url}: sha256 {h.hexdigest()} is not the pinned {sha256}")
    part.rename(path)
    return path


def source(name):
    url, sha = SOURCES[name]
    return download(url, coco.ROOT / name, sha)


def zipped_json(path, member=None):
    with zipfile.ZipFile(path) as z, z.open(member or z.namelist()[0]) as f:
        return json.load(f)


def instances():
    """instances_val2014.json without the polygons, which are most of its 160 MB and are not used."""
    local = coco.ROOT / "instances_val2014.json"
    if local.exists():
        raw = local.read_bytes()
    else:
        with zipfile.ZipFile(source("annotations_trainval2014.zip")) as z:
            raw = z.read("annotations/instances_val2014.json")
    return json.loads(re.sub(rb'"segmentation":\s*(\[\[.*?\]\]|\{.*?\}),', b"", raw))


def image_number(x):
    return int(re.fullmatch(r"COCO_val2014_(\d{12})\.jpg", Path(x["image"]).name).group(1))


def build_manifest(karpathy, inst, vg_ids, lvis_val_ids):
    """One compact row per image, in the fixed order: references, instance categories, size, overlap flags."""
    names = {c["id"]: c["name"] for c in inst["categories"]}
    size = {i["id"]: (i["width"], i["height"]) for i in inst["images"]}
    rows = {}
    for x in karpathy:
        i = image_number(x)
        rows[i] = dict(image_id=i, file=Path(x["image"]).name, captions=x["caption"], objects=set(), width=size[i][0],
                       height=size[i][1], in_vg=i in vg_ids, in_lvis_val=i in lvis_val_ids)
    for a in inst["annotations"]:
        if a["image_id"] in rows:
            rows[a["image_id"]]["objects"].add(names[a["category_id"]])
    for r in rows.values():
        r["objects"] = sorted(r["objects"])
    return [rows[i] for i in coco.fixed_order(rows)]


def check_disjoint(rows, other):
    """No dev or fit image may be in `other` (Karpathy test; for fit also dev), by COCO image id."""
    shared = {r["image_id"] for r in rows} & {image_number(x) for x in other}
    if shared:
        raise ValueError(f"{len(shared)} dev images are in a split that must be disjoint, e.g. {min(shared)}")


def prepare(a):
    source("chair_synonyms.txt")
    path, n = coco.manifest_path(a.split), coco.SHARD * coco.SHARDS[a.split]
    if not path.exists():
        vg = {x["coco_id"] for x in zipped_json(source("vg_image_data.json.zip")) if x["coco_id"]}
        lvis = {x["id"] for x in zipped_json(source("lvis_v1_val.json.zip"))["images"]}
        rows = build_manifest(cache.load_json(source(KARPATHY[a.split])), instances(), vg, lvis)
        if len(rows) != 5000:
            raise ValueError(f"expected 5,000 Karpathy {a.split} images, found {len(rows)}")
        cache.save_json(dict(order_seed=config.SEED, images=rows[coco.START[a.split]:coco.START[a.split] + n]), path)
    rows = coco.manifest(a.split)
    if len(rows) != n or len({r["image_id"] for r in rows}) != n:
        raise ValueError(f"{path} does not hold {n} different images")
    if a.split != "test":
        check_disjoint(rows, cache.load_json(source(KARPATHY["test"])))
    if a.split == "fit":
        check_disjoint(rows, [dict(image=r["file"]) for r in coco.manifest("dev")])
    print(a.split, len(rows), "images;", sum(r["in_vg"] for r in rows), "also in Visual Genome;",
          sum(r["in_lvis_val"] for r in rows), "in LVIS v1 validation;",
          sum(r["in_lvis_val"] and not r["in_vg"] for r in rows), "outside VG and in LVIS validation;",
          sum(not r["objects"] for r in rows), "without instance annotations")
    if a.no_images:
        return
    from PIL import Image

    def fetch(iid):
        r = coco.row(iid)
        path = coco.IMAGES / r["file"]
        for attempt in range(4):
            try:
                download(IMAGE_URL + r["file"], path)
                with Image.open(path) as im:
                    im.load()
                    if im.size != (r["width"], r["height"]):
                        raise IOError(f"size {im.size} differs from the annotation")
                return
            except OSError as e:                              # URLError, timeouts and broken JPEGs are OSErrors
                path.unlink(missing_ok=True)
                if attempt == 3:
                    raise IOError(f"{r['file']}: {e}") from e

    ids = [i for split in a.splits for i in data.ids(split)]
    with ThreadPoolExecutor(32) as ex:
        list(ex.map(fetch, ids))
    print(len(ids), "images ready in", coco.IMAGES)


# ------------------------------------------------------------------------------------------------------ GPU stages
def image_batches(split, bs):
    """Batches of decoded images, always one batch ahead of the GPU."""
    ids = data.ids(split)
    chunks = [ids[s:s + bs] for s in range(0, len(ids), bs)]
    with ThreadPoolExecutor(4) as ex:
        load = lambda c: [ex.submit(data.load_image, i) for i in c]
        ahead = load(chunks[0])
        for n in range(len(chunks)):
            now, ahead = ahead, load(chunks[n + 1]) if n + 1 < len(chunks) else None
            yield n * bs, [f.result() for f in now]


def features(a):
    """Same calls and batch sizes as scripts/02, which is not reused because it rewrites owl/class_queries.npy."""
    from lcr import check
    from lcr.captioner import Captioner
    for what in a.what:
        path = cache.blip_path if what == "blip" else cache.owl_path
        todo = [split for split in a.splits if not path(split).exists()]
        model = (Captioner() if what == "blip" else check.Detector()) if todo else None
        for split in todo:
            n = data.num_images(split)
            if what == "blip":
                tmp = path(split).with_suffix(".tmp.npy")
                mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(n, 577, 768))
                for s, imgs in image_batches(split, 32):
                    mm[s:s + len(imgs)] = model.encode_images(imgs).float().cpu().numpy().astype(np.float16)
                mm.flush(); del mm
                tmp.rename(path(split))
            else:
                props, sizes = [], []
                for _, imgs in image_batches(split, 8):
                    props += model.proposals(imgs); sizes += [im.size for im in imgs]
                cache.save_owl(split + ".tmp", props, sizes)
                path(split + ".tmp").rename(path(split))
            print(what, split, "cached", flush=True)


def frozen_models():
    """Decoder A and SAM on one device. SamBoxes reads only local files."""
    from huggingface_hub import snapshot_download
    from lcr.captioner import Captioner
    from lcr.look_v4 import SamBoxes
    cap = Captioner(decoder_weights=str(config.CACHE / "ckpt" / "decoder_A.pt"))
    snapshot_download("facebook/sam-vit-base", allow_patterns=["*.json", "*.safetensors"])
    return cap, SamBoxes(dev=cap.dev)


def records(a):
    from lcr import pipeline
    todo = [split for split in a.splits if not records_path(split).exists()]
    if not todo:
        return
    if pipeline.lcr_tag() != "lcr4":
        raise ValueError("expected Check S4 as the default bundle")
    cap, sam = frozen_models()
    for split in todo:
        rows = [r for r, _ in pipeline.run_lcr(cap, data.ids(split), sam=sam)]
        write(rows, records_path(split))
        print("records", split, sum(len(r["claims"]) for r in rows), "claims", flush=True)


def signals(a):
    """scripts/21 unchanged. It also reads the Flickr8k train features: 'average image' = mean of half B."""
    stems = [records_path(split).stem for split in a.splits if not signals_path(split).exists()]
    if stems:
        argv, sys.argv = sys.argv, ["21_caption_signals.py", "--stems", *stems, "--decoder", "A"]
        try:
            runpy.run_path(str(config.ROOT / "scripts" / "21_caption_signals.py"), run_name="__main__")
        finally:
            sys.argv = argv


def write(obj, path):
    """Atomic, so that a killed job never leaves a file that a resumed run would trust."""
    tmp = path.with_suffix(".tmp")
    cache.save_json(obj, tmp)
    tmp.rename(path)


def load_rows(split, bundle_id):
    rows = cache.load_json(records_path(split))
    if [r["id"] for r in rows] != data.ids(split) or {r["bundle_id"] for r in rows} != {bundle_id}:
        raise ValueError(f"{records_path(split)} does not match the manifest or the current Check bundle")
    return rows


def save_output(split, system, captions, bundle_id, **meta):
    write(dict(system=system, bundle_id=bundle_id, captions=captions, **meta), output_path(split, system))


def guided_systems(rows, sig, model, regenerate, recheck):
    """B0, B1, LCR-G, LCR-A, LCR-A+ as in scripts/53 `guided`, and the random control LCR-R.

    regenerate(image id, plan) -> caption; recheck({image id: caption}) -> rows of Look + Check on those captions.
    Returns {system: (captions, proposed, accepted)}."""
    b0 = {r["id"]: r["draft"] for r in rows}
    views = {"LCR-G": rows, "LCR-A": [trust.arbitrate(r, sig[r["id"]], model) for r in rows],
             "LCR-Aplus": [trust.arbitrate(r, sig[r["id"]], model, proactive=True) for r in rows]}
    memo, made = {}, {}
    for name, view in views.items():
        made[name] = {}
        for r in view:
            p = guided.plan(r)
            if p is None:
                continue
            key = (r["id"], p["prefix"], tuple(p["banned"]))
            if key not in memo:
                memo[key] = regenerate(r["id"], p)
            made[name][r["id"]] = memo[key]
    pairs, ok = sorted({(i, t) for g in made.values() for i, t in g.items()}), {}
    while pairs:                                              # one caption per image and pass
        batch = {}
        for i, t in pairs:
            batch.setdefault(i, t)
        ok.update({(r["id"], batch[r["id"]]): guided.accept(r) for r in recheck(batch)})
        pairs = [q for q in pairs if q not in ok]
    out = {"B0": (b0, 0, 0)}
    n = sum(ok[i, t] and t != b0[i] for i, t in made["LCR-Aplus"].items())
    r_ = guided.random_control(rows, lambda r, c: trust.features(c, sig[r["id"]]) is not None, n,
                               np.random.default_rng(config.SEED), regenerate)
    out["LCR-R"] = ({**b0, **r_}, n, len(r_))
    b1 = {r["id"]: guided.b1(r) for r in rows}
    changed = sum(b1[i] != b0[i] for i in b0)
    out["B1"] = (b1, changed, changed)
    for name, g in made.items():
        kept = {i: t for i, t in g.items() if ok[i, t]}
        out[name] = ({**b0, **kept}, len(g), len(kept))
    return out


GUIDED = ("B0", "B1", "LCR-G", "LCR-A", "LCR-Aplus", "LCR-R")


def guided_stage(a):
    import torch
    from lcr import pipeline
    from lcr.region_evidence import RegionChecker
    todo = [split for split in a.splits if not all(output_path(split, s).exists() for s in GUIDED)]
    if not todo:
        return
    bundle_id, model = RegionChecker.load().bundle["id"], cache.load_json(TRUST)
    if model["bundle_id"] != bundle_id:
        raise ValueError("retell_trust.json was fitted for another Check bundle")
    cap, sam = frozen_models()
    for split in todo:
        mm = cache.open_blip(split)
        emb = lambda iid: torch.from_numpy(np.array(mm[data.parse_id(iid)[1]])).float().to(cap.dev)
        made = guided_systems(load_rows(split, bundle_id), cache.load_json(signals_path(split)), model,
                              lambda iid, p: guided.regenerate(cap, emb(iid), p),
                              lambda batch: [r for r, _ in pipeline.run_lcr(cap, list(batch), texts_by_id=batch, sam=sam)])
        for name, (captions, proposed, accepted) in made.items():
            save_output(split, name, captions, bundle_id, proposed=proposed, accepted=accepted)
            print(split, name, "proposed", proposed, "accepted", accepted, flush=True)


def trained(a):
    import torch
    from lcr import pipeline, retell
    from lcr.captioner import Captioner
    from lcr.region_evidence import RegionChecker
    if not a.names:
        raise SystemExit("--names is required")
    checker = RegionChecker.load()
    bundle_id = checker.bundle["id"]
    train = runpy.run_path(str(config.ROOT / "scripts" / "06_train_retell.py"), run_name="retell_train")
    for name in a.names:
        mode = name.split("_")[0]
        if mode not in ("ours", "b0plus"):
            raise SystemExit(f"{name}: expected b0plus_* or ours_*")
        todo = [split for split in a.splits if not output_path(split, name).exists()]
        if not todo:
            continue
        ckpt = config.CACHE / "ckpt" / f"retell_{name}_A.pt"
        side = ckpt.with_suffix(".json")
        if side.exists() and cache.load_json(side)["bundle_id"] != bundle_id:
            raise ValueError(f"{name} was trained with another Check bundle")
        cap = Captioner(decoder_weights=str(config.CACHE / "ckpt" / "decoder_A.pt"))
        pathway = retell.RetellPathway(cap.model).to(cap.dev).install(cap.model.text_decoder)
        retell.load_pathway_state(pathway, torch.load(ckpt, map_location=cap.dev)).eval()
        for split in todo:
            rows = load_rows(split, bundle_id)
            captions, _ = train["evaluate"](cap, pathway, train["Bank"](rows, checker.queries), [r["id"] for r in rows],
                                            mode, pipeline.thresholds(), {}, condition="real")
            save_output(split, name, captions, bundle_id)
            print(split, name, "done", flush=True)
        del cap, pathway
        torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------------------------------- score
def statistics(t, n):
    """Table entries from column sums `t` (..., len(COLUMNS)) over `n` images."""
    t = np.asarray(t, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return dict(CHAIR_i=100 * t[..., 2] / t[..., 1], CHAIR_s=100 * t[..., 3] / n, recall=100 * t[..., 5] / t[..., 4],
                    claims_per_image=t[..., 1] / n, CIDEr=t[..., 0] / n)


def table(per, references, n_boot=2000, seed=config.SEED):
    """per: {system: (images, COLUMNS)}. Paired bootstrap: every system sees the same resampled images. The CIDEr
    column holds per-image scores, so document frequencies stay those of the evaluated set."""
    n = len(next(iter(per.values())))
    w = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=n_boot).astype(float)
    full = {s: statistics(m.sum(0), n) for s, m in per.items()}
    boot = {s: statistics(w @ m, n) for s, m in per.items()}
    ci = lambda x: [float(v) for v in np.nanquantile(x, [.025, .975])]
    out = {}
    for s, m in per.items():
        out[s] = {k: float(v) for k, v in full[s].items()}
        out[s]["ci95"] = {k: ci(v) for k, v in boot[s].items()}
        out[s]["changed"] = 100 * float(m[:, 6].mean())
        out[s]["changes"] = {c: int(m[:, j].sum()) for j, c in enumerate(COLUMNS) if j >= 6}
        out[s]["counts"] = {c: int(v) for c, v in zip(COLUMNS[1:6], m.sum(0)[1:6])}
        for ref in references:
            if ref != s:
                out[s]["vs_" + ref] = {k: dict(diff=float(full[s][k] - full[ref][k]), ci95=ci(boot[s][k] - boot[ref][k]))
                                       for k in full[s]}
    return out


def score_captions(captions, drafts, rows, metric):
    """captions/drafts: {id: text}; rows: {id: manifest row}. One line of COLUMNS per image, in the order of `rows`."""
    from pycocoevalcap.cider.cider import Cider
    tok = lambda s: " ".join(claims.words(s))
    ids = list(rows)
    _, cid = Cider().compute_score({i: [tok(c) for c in rows[i]["captions"]] for i in ids}, {i: [tok(captions[i])] for i in ids})
    truth = {i: metric.ground_truth(rows[i]["objects"], rows[i]["captions"]) for i in ids}

    def edits(i):
        if captions[i] == drafts[i]:
            return [0] * 5
        old, new = set(metric.mentions(drafts[i])), set(metric.mentions(captions[i]))
        gone, came = old - new, new - old
        return [1, len(gone - truth[i]), len(gone & truth[i]), len(came - truth[i]), len(came & truth[i])]
    return np.array([[cid[j], *metric.counts(captions[i], truth[i]), *edits(i)] for j, i in enumerate(ids)], float)


def collect(splits):
    """Every coco_eval_<split>_*.json: (ids, {system: {id: caption}}, {system: why not scored}, {system: metadata})."""
    found = {}
    for split in splits:
        for f in sorted(P.glob(f"coco_eval_{split}_*.json")):
            d = cache.load_json(f)
            if split in found.setdefault(d["system"], {}):
                raise ValueError(f"two files hold system {d['system']} on {split}; one is {f.name}")
            found[d["system"]][split] = d
    ids = [i for split in splits for i in data.ids(split)]
    systems, skipped, meta = {}, {}, {}
    for s, parts in found.items():
        if missing := [x for x in splits if x not in parts]:
            skipped[s] = "no output for " + ", ".join(missing)
            continue
        captions = {i: c for d in parts.values() for i, c in d["captions"].items()}
        bundles = {d.get("bundle_id") for d in parts.values()}
        if set(captions) != set(ids):
            skipped[s] = (f"captions do not cover the images: {len(set(ids) - set(captions))} missing, "
                          f"{len(set(captions) - set(ids))} unknown")
        elif len(bundles) > 1:
            skipped[s] = "its shards come from different Check bundles"
        else:
            systems[s] = captions
            meta[s] = dict(bundle_id=bundles.pop(), **{x: sum(d[x] for d in parts.values()) for x in ("proposed", "accepted")
                                                       if all(x in d for d in parts.values())})
    return ids, systems, skipped, meta


def score(a):
    ids, systems, skipped, meta = collect(a.splits)
    for s, why in skipped.items():
        print(f"NOT scored: {s}: {why}")
    if "B0" not in systems:
        raise SystemExit("no complete B0 output for these shards: run the guided stage first")
    if unknown := [s for s in a.reference if s not in systems]:
        raise SystemExit(f"--reference {', '.join(unknown)}: not among the scored systems {', '.join(systems)}")
    metric = chair.Chair.load(source("chair_synonyms.txt"))
    rows = {i: coco.row(i) for i in ids}
    per = {s: score_captions(c, systems["B0"], rows, metric) for s, c in systems.items()}
    references = ["B0"] + ["LCR-R"] * ("LCR-R" in systems) + sorted(s for s in systems if s.startswith("b0plus"))
    references = list(dict.fromkeys(references + a.reference))
    groups = {"all": np.ones(len(ids), bool), "outside_visual_genome": np.array([not rows[i]["in_vg"] for i in ids]),
              "in_lvis_validation": np.array([rows[i]["in_lvis_val"] for i in ids])}
    groups["outside_vg_and_in_lvis_validation"] = groups["outside_visual_genome"] & groups["in_lvis_validation"]
    result = dict(dataset=f"COCO 2014 Karpathy {'test' if a.split == 'test' else 'val, development subset'}", split=a.split,
                  images=len(ids), shards=a.shards, not_scored=skipped,
                  metric=f"CHAIR, rules of github.com/LisaAnne/Hallucination@{CHAIR_COMMIT[:8]}, see lcr/chair.py",
                  tokeniser="claims.words for CIDEr (not PTB): comparable between our systems only",
                  references=references, bootstrap="paired, image level, 2000 resamples, no correction "
                  "for multiple comparisons", trust_sha256=hashlib.sha256(TRUST.read_bytes()).hexdigest(),
                  system_metadata=meta, groups={})
    for g, keep in groups.items():
        if keep.any():
            result["groups"][g] = dict(images=int(keep.sum()), systems=table({s: m[keep] for s, m in per.items()}, references))
    path = config.RESULTS / f"coco_chair_{'dev_' if a.split == 'dev' else ''}{len(ids)}.json"
    cache.save_json(result, path)
    for s, r in result["groups"]["all"]["systems"].items():
        d = r.get("vs_B0", {}).get("CHAIR_i")
        c = r["changes"]
        print(f"{s:24s} CHAIR_i {r['CHAIR_i']:.2f} CHAIR_s {r['CHAIR_s']:.2f} recall {r['recall']:.1f} "
              f"claims {r['claims_per_image']:.2f} CIDEr {r['CIDEr']:.3f} changed {c['changed']} "
              f"removed {c['removed_hallucinated']} hall/{c['removed_real']} real added {c['added_hallucinated']} hall/{c['added_real']} real"
              + (f"  dCHAIR_i vs B0 {d['diff']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]" if d else ""))
    print("->", path)


STAGES = dict(prepare=prepare, features=features, records=records, signals=signals, guided=guided_stage, trained=trained,
              score=score)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--split", required=True, choices=list(coco.PREFIX), help="dev, fit: disjoint parts of Karpathy val; test: Karpathy test")
    ap.add_argument("--shards", nargs="+", type=int, help="1,000-image parts, default all; `--shards 0` is a fixed-seed subset")
    ap.add_argument("--what", nargs="+", default=["blip", "owl"], choices=["blip", "owl"])
    ap.add_argument("--names", nargs="*", default=[], help="trained pathways, e.g. b0plus_s4c_lcr4 ours_s4c_lcr4")
    ap.add_argument("--no-images", action="store_true", help="prepare: annotations only")
    ap.add_argument("--reference", nargs="*", default=[],
                    help="score: also take paired differences against these systems (always: B0, LCR-R, b0plus_*)")
    a = ap.parse_args()
    a.shards = sorted(set(range(coco.SHARDS[a.split]) if a.shards is None else a.shards))
    if not a.shards or not set(a.shards) <= set(range(coco.SHARDS[a.split])):
        ap.error(f"{a.split} has shards 0 to {coco.SHARDS[a.split] - 1}")
    a.splits = [coco.split_name(k, a.split) for k in a.shards]
    frozen = config.RESULTS / "retell_frozen.json"
    if a.split == "test" and a.stage in FROZEN_ONLY and not frozen.exists():
        ap.error(f"the Karpathy test split is read once, after the method is frozen in {frozen}")
    if a.split == "fit" and a.stage in FROZEN_ONLY:
        ap.error("the fit split only fits gates; systems are compared on dev")
    coco.register()
    STAGES[a.stage](a)


if __name__ == "__main__":
    main()
