"""Features of object claims for the learned Check (protocol, "Öğrenilmiş Check"). GPU; images are read directly.

    python explore/learned/claim_features.py --split train --images 12000 --part 0 3     # COCO train2014: writes three kinds of drafts, labels them
    python explore/learned/claim_features.py --split cocofit0 cocodev0 ...               # stored beam, n1, n2 (and git) drafts of our own splits
    python explore/learned/claim_features.py --split cocofit0 --candidates              # every rewrite of explore/learned/candidates_<split>.json
Writes data/cache/learned/<split>[_part].npz: hidden (claims x places x layers x 768), region and query embeddings, scalars, labels, keys.
"""
import argparse
import json
import re
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(HERE.parent / "evidence"), str(HERE.parent / "zoom")]
from human_gate import coco_object  # noqa: E402
from lcr import cache, chair, claims, coco, config, data, look, look_v4  # noqa: E402

OUT, LAYERS, DRAWS, P = config.CACHE / "learned", (4, 6, 8, 10, 12), 20, config.CACHE / "pipeline"
SAMPLING = dict(n1=dict(top_p=.9, temperature=1.0), n2=dict(top_p=.95, temperature=1.3))
SCALARS = ("margin", "share", "lp", "entropy", "gap", "rel_pos", "attention", "area", "image_margin")


def train_manifest(n, seed=2014):
    """Fixed random train2014 images with object names and captions; kept in one small file."""
    dst = OUT / f"train_manifest_{n}.json"
    if not dst.exists():
        z = zipfile.ZipFile(coco.ROOT / "annotations_trainval2014.zip"); read = lambda m: json.loads(re.sub(rb'"segmentation":\s*(\[\[.*?\]\]|\{.*?\}),', b"", z.read(f"annotations/{m}_train2014.json")))
        d, c = read("instances"), read("captions"); names = {x["id"]: x["name"] for x in d["categories"]}; ids = sorted(i["id"] for i in d["images"]); pick = {ids[i] for i in np.random.default_rng(seed).permutation(len(ids))[:n]}
        rows = {i["id"]: dict(id=f"train2014_{i['id']}", file=i["file_name"], objects=set(), captions=[]) for i in d["images"] if i["id"] in pick}
        for a in d["annotations"]:
            if a["image_id"] in rows:
                rows[a["image_id"]]["objects"].add(names[a["category_id"]])
        for a in c["annotations"]:
            if a["image_id"] in rows:
                rows[a["image_id"]]["captions"].append(a["caption"])
        OUT.mkdir(parents=True, exist_ok=True); cache.save_json([dict(r, objects=sorted(r["objects"])) for _, r in sorted(rows.items())], dst)
    return cache.load_json(dst)


def train_image(r):
    f = coco.ROOT / "train2014" / r["file"]
    for k in range(4):
        try:
            if not f.exists():
                f.parent.mkdir(exist_ok=True); tmp = f.with_suffix(f".part{r['id']}"); tmp.write_bytes(urllib.request.urlopen("http://images.cocodataset.org/train2014/" + r["file"], timeout=60).read()); tmp.rename(f)
            with Image.open(f) as im:
                return im.convert("RGB")
        except OSError:
            f.unlink(missing_ok=True)
            if k == 3:
                raise


class Extractor:
    def __init__(self):
        from lcr import check
        from lcr.captioner import Captioner
        from lcr.region_evidence import RegionChecker
        self.cap = Captioner(decoder_weights=str(config.CACHE / "ckpt" / "decoder_A.pt")); self.det = check.Detector(); self.checker = RegionChecker.load(); self.metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt")
        self.heads = look_v4.selection()[0]["heads"]; self.sigma = config.LOOK_RULES_BY_KIND["thing"]["sigma"]; self.rows = []

    def sample(self, emb, n, **kw):
        c, enc = self.cap, emb.repeat_interleave(n, 0)
        with torch.autocast(c.dev.type, torch.float16, enabled=c.dev.type == "cuda"):                 # training drafts only: our own splits keep their stored captions and shares
            return c.decode(c.model.text_decoder.generate(input_ids=torch.full((len(enc), 1), c.bos, dtype=torch.long, device=c.dev), encoder_hidden_states=enc, encoder_attention_mask=torch.ones(enc.shape[:2], dtype=torch.long, device=c.dev),
                            do_sample=True, max_new_tokens=30, min_new_tokens=5, eos_token_id=c.sep, pad_token_id=c.pad, **kw))

    @torch.no_grad()
    def claims(self, iid, drafts, emb, prop, share, truth, bs=32):
        """One row per claim that COCO can judge, whether or not today's gate would look at it. drafts: {source: caption} of one image, read together."""
        from lcr.region_evidence import proposal_logits
        cap, todo = self.cap, []; allowed = self.checker_classes()
        for source, text in drafts.items():
            ids, _ = cap.encode_captions([text]); words, pos = cap.word_alignment(ids[0]); found = [c for c in claims.extract_from_words(words) if c.kind == "thing" and c.cls in allowed]
            found = [(c, coco_object(text, dict(cls=c.cls), self.metric)) for c in found]; found = [(c, o) for c, o in found if o]
            if found:
                todo.append((source, text, pos, found))
        if not todo:
            return
        lg = proposal_logits(prop, self.checker.queries);
        for b in range(0, len(todo), bs):
            part = todo[b:b + bs]; ids, mask = cap.encode_captions([t[1] for t in part]); ids, mask = ids.to(cap.dev), mask.to(cap.dev); e = emb.expand(len(ids), -1, -1)
            with cap._capture_cross_attention() as store:
                out = cap.model.text_decoder(input_ids=ids, attention_mask=mask, encoder_hidden_states=e, encoder_attention_mask=torch.ones(e.shape[:2], dtype=torch.long, device=cap.dev), output_hidden_states=True)
            attn, H = torch.stack(store, dim=1), torch.stack([out.hidden_states[l] for l in LAYERS], 1)
            for n, (source, _, pos, found) in enumerate(part):
                T = int(mask[n].sum())
                for c, o in found:
                    p = pos[c.index]; end = pos[c.index + 1] - 1 if c.index + 1 < len(pos) else T - 2; m = look.smooth_map(look_v4.attention_map(attn[n], p, T - 1, self.heads), self.sigma); rec = self.checker.record(c.cls, m, prop, logits=lg)
                    if rec.get("tau_claim") is None or not rec["regions"]:
                        continue
                    lp = torch.log_softmax(out.logits[n, p - 1].float(), -1); top = lp.topk(2).values; k = self.cls[c.cls]; reg = rec["region_indices"][0]; box = rec["regions"][0]["box"]
                    self.rows.append(dict(id=iid, source=source, cls=c.cls, obj=o, right=o in truth, veto=rec["s_image_veto"] - rec["tau_claim"], scalars=[rec["s_claim"] - rec["tau_claim"], share.get(c.cls, 0.), float(lp[ids[n, p]]), float(-(lp.exp() * lp).sum()), float(top[0] - top[1]), p / T, rec["regions"][0]["attention_weight"],
                                         (box[2] - box[0]) * (box[3] - box[1]), float(lg[:, k].max()) - rec["tau_claim"]],
                                         hidden=H[n][:, [p - 1, end]].transpose(0, 1).half().cpu().numpy(), region=np.asarray(prop["embeds"][reg], np.float16), query=k))

    def checker_classes(self):
        if not hasattr(self, "cls"):
            from lcr.vocab import CLASS_INDEX
            self.cls = CLASS_INDEX
        return self.cls

    def save(self, name):
        R = self.rows; OUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT / f"{name}.npz", hidden=np.stack([r["hidden"] for r in R]), region=np.stack([r["region"] for r in R]), query=np.array([r["query"] for r in R]), queries=self.checker.queries.astype(np.float32), scalars=np.array([r["scalars"] for r in R], np.float32),
                            right=np.array([r["right"] for r in R]), key=np.array([(r["id"], r["source"], r["cls"], r["obj"]) for r in R])); print(name, len(R), "claims", int(sum(not r["right"] for r in R)), "wrong", flush=True); self.rows = []


def share_of(texts):
    S = [{c.cls for c in claims.extract(t)} for t in texts]; return {c: sum(c in s for s in S) / len(S) for c in set().union(*S)} if S else {}


def main():
    from zoom import encode
    ap = argparse.ArgumentParser(); ap.add_argument("--split", nargs="+", required=True); ap.add_argument("--images", type=int, default=12000); ap.add_argument("--part", type=int, nargs=2, default=(0, 1)); ap.add_argument("--limit", type=int); ap.add_argument("--candidates", nargs="?", const=""); ap.add_argument("--bs", type=int, default=8)
    a = ap.parse_args(); config.require_frozen(*a.split); coco.register(); X = Extractor()
    for split in a.split:
        name = f"train_{a.part[0]}of{a.part[1]}" if split == "train" else f"cand_{a.candidates}{split}" if a.candidates is not None else split
        if (OUT / f"{name}.npz").exists():
            continue
        if split == "train":
            todo = train_manifest(a.images)[a.part[0]::a.part[1]][:a.limit]; load, truth = train_image, lambda r: X.metric.ground_truth(r["objects"], r["captions"])
        else:
            files = {s: P / f"A_{split}{'' if s == 'beam' else '-' + s}_lcr4.json" for s in ("beam", "n1", "n2", "git")}; text = {s: {r["id"]: r["draft"] for r in cache.load_json(f)} for s, f in files.items() if f.exists()}
            f = P / f"A_{split}_lcr4_cons100.json"; shares = {i: {c: sum(map(int, h[:50])) / 50 for c, h in v["hits"].items()} for i, v in cache.load_json(f).items()} if f.exists() else {i: v["sample"] for i, v in cache.load_json(P / "draws50" / f"A_{split}_lcr4_cons.json").items()}
            if a.candidates is not None:                                               # {image: {number: text}}; the number is kept as the source
                C = cache.load_json(HERE / f"candidates_{a.candidates}{split}.json"); text = dict(beam={i: "" for i in C})
            todo = [coco.row(i) | dict(id=i) for i in text["beam"]][:a.limit]; load, truth = lambda r: data.load_image(r["id"]), lambda r: X.metric.ground_truth(r["objects"], r["captions"])
        with ThreadPoolExecutor(8) as ex:
            ahead = [ex.submit(lambda b=b: [load(r) for r in todo[b:b + a.bs]]) for b in range(0, min(len(todo), 4 * a.bs), a.bs)]
            for b in range(0, len(todo), a.bs):
                part, ims = todo[b:b + a.bs], ahead.pop(0).result(); nxt = b + 4 * a.bs
                if nxt < len(todo):
                    ahead.append(ex.submit(lambda b=nxt: [load(r) for r in todo[b:b + a.bs]]))
                with torch.no_grad():
                    emb, props = encode(X.cap, ims).float(), X.det.proposals(ims)
                    if split == "train":
                        torch.manual_seed(config.SEED + b + 10**7 * (a.part[0] + 1)); torch.cuda.manual_seed_all(config.SEED + b + 10**7 * (a.part[0] + 1)); beam = X.cap.decode(X.cap.generate(emb)); one = {s: X.sample(emb, 1, **k) for s, k in SAMPLING.items()}; many = X.sample(emb, DRAWS, **SAMPLING["n1"])
                for n, r in enumerate(part):
                    drafts = dict(beam=beam[n], n1=one["n1"][n], n2=one["n2"][n]) if split == "train" else C[r["id"]] if a.candidates is not None else {s: t[r["id"]] for s, t in text.items()}; share = share_of(many[n * DRAWS:(n + 1) * DRAWS]) if split == "train" else shares[r["id"]]; tr = truth(r)
                    X.claims(r["id"], drafts, emb[n:n + 1], props[n], share, tr)
                if b % (50 * a.bs) == 0:
                    print(name, b, "/", len(todo), len(X.rows), flush=True)
        X.save(name + ("_limit" if a.limit else ""))


if __name__ == "__main__":
    main()
