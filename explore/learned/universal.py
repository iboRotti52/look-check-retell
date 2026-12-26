"""The wide Check: every COCO object that a caption names, people and words outside our list included (protocol, "geniş Check"). GPU.

    python explore/learned/universal.py captions --part 0 8        # train2014: beam, n1 and n2 captions of every image -> u_captions_<k>of<n>.json
    python explore/learned/universal.py features --part 0 8        # images with a wrong word, and 15% of the others -> u_train_<k>of<n>.npz
    python explore/learned/universal.py own --split cocofit0 ...    # stored drafts of our own splits, 50 draws -> u_<split>.npz
Nothing here uses the S4 thresholds. Labels: COCO train2014 instances and captions through the CHAIR word lists.
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE), str(HERE.parent / "zoom"), str(HERE.parent / "evidence"), str(HERE.parent / "combined"), str(ROOT), str(ROOT / "scripts")]
from claim_features import DRAWS, LAYERS, OUT, P, SAMPLING, Extractor, train_image, train_manifest  # noqa: E402
from offlist_extract import positions  # noqa: E402
from zoom import encode  # noqa: E402
from lcr import cache, claims, coco, config, data, look, look_v4, naming, vocab  # noqa: E402
from lcr.region_evidence import candidates, proposal_logits  # noqa: E402

SKIP, KEEP, IMAGES = {"orange"}, .15, 82783
EYE_IMAGES = 20000                                                                              # train2014 images of the region eye; the wide Check never trains on them
SCALARS = ("look_logit", "image_logit", "share", "lp", "entropy", "gap", "rel_pos", "attention", "area", "person", "listed", "eye_image", "eye_look", "eye_rival", "eye_background", "det_eye", "det_rival", "det_background")


def halves():
    """(images of the region eye, images of the wide Check): a fixed random split of train2014."""
    rows = train_manifest(IMAGES); at = np.random.default_rng(77).permutation(len(rows)); return [rows[i] for i in sorted(at[:EYE_IMAGES])], [rows[i] for i in sorted(at[EYE_IMAGES:])]


class Reader(Extractor):
    def __init__(self):
        super().__init__(); self.names = sorted(set(self.metric.node.values()) - SKIP); self.at = {n: k for k, n in enumerate(self.names)}; self.queries = self.det.text_embeddings([naming.WORD.get(n, n) for n in self.names]); self.rule = self.checker.bundle["look"]
        self.listed = {self.metric.node.get(self.metric.singular(w)) for w, c in vocab.SURFACE_TO_CLASS.items() if vocab.KIND[c] == "thing"} - {None}; self.image_logits = {}; self.eye = torch.load(OUT / "probe.pt", map_location="cpu", weights_only=True)

    def words(self, text):
        """[(object, index of its head word)] of the COCO objects in a caption."""
        ws = claims.words(text); seen = set(self.metric.mentions(text)) - SKIP; return ws, [(o, i) for o, i in positions(self.metric, ws).items() if o in seen]

    @torch.no_grad()
    def read(self, iid, drafts, emb, prop, draws, truth, bs=32):
        cap = self.cap; said = [set(self.metric.mentions(t)) for t in draws]; todo = []; lg = proposal_logits(prop, self.queries); z = (torch.as_tensor(np.asarray(prop["embeds"], np.float32)) - self.eye["mu"]) / self.eye["sd"] @ self.eye["weight"].T + self.eye["bias"]; seen = torch.log_softmax(z, 1).numpy(); col = {n: k for k, n in enumerate(self.eye["names"])}; self.image_logits[iid] = lg.max(0).astype(np.float16)
        for source, text in drafts.items():
            ws, found = self.words(text)
            if not found:
                continue
            ids, _ = cap.encode_captions([text]); words, pos = cap.word_alignment(ids[0])
            if words == ws:
                todo.append((source, text, pos, found))
            else:
                self.lost = getattr(self, "lost", 0) + 1
        for b in range(0, len(todo), bs):
            part = todo[b:b + bs]; ids, mask = cap.encode_captions([t[1] for t in part]); ids, mask = ids.to(cap.dev), mask.to(cap.dev); e = emb.expand(len(ids), -1, -1)
            with cap._capture_cross_attention() as store:
                out = cap.model.text_decoder(input_ids=ids, attention_mask=mask, encoder_hidden_states=e, encoder_attention_mask=torch.ones(e.shape[:2], dtype=torch.long, device=cap.dev), output_hidden_states=True)
            attn, H = torch.stack(store, dim=1), torch.stack([out.hidden_states[l] for l in LAYERS], 1)
            for n, (source, _, pos, found) in enumerate(part):
                T = int(mask[n].sum())
                for o, at in found:
                    p = pos[at]; end = pos[at + 1] - 1 if at + 1 < len(pos) else T - 2; m = look.smooth_map(look_v4.attention_map(attn[n], p, T - 1, self.heads), self.sigma); top, w = candidates(m, prop, "thing", self.rule)
                    if not len(top):
                        continue
                    lp = torch.log_softmax(out.logits[n, p - 1].float(), -1); two = lp.topk(2).values; k, g = self.at[o], int(top[0]); best = int(lg[:, k].argmax()); box = prop["boxes"][g]; e, d, c = seen[g], seen[best], col[o]      # best: the detector's own place for the word
                    self.rows.append(dict(id=iid, source=source, obj=o, right=o in truth, query=k, region=np.asarray(prop["embeds"][g], np.float16), region_det=np.asarray(prop["embeds"][best], np.float16), box=np.asarray(box, np.float32), hidden=H[n][:, [p - 1, end]].transpose(0, 1).half().cpu().numpy(),
                                          scalars=[float(lg[g, k]), float(lg[:, k].max()), sum(o in s for s in said) / len(said), float(lp[ids[n, p]]), float(-(lp.exp() * lp).sum()), float(two[0] - two[1]), p / T, float(w[0]), float((box[2] - box[0]) * (box[3] - box[1])), float(o == "person"), float(o in self.listed), float(seen[:, c].max()), float(e[c]), float(e[c] - np.delete(e[:-1], c).max()), float(e[-1]), float(d[c]), float(d[c] - np.delete(d[:-1], c).max()), float(d[-1])]))

    def store(self, name):
        R = self.rows; ids = sorted(self.image_logits); np.savez_compressed(OUT / f"{name}.npz", **{k: np.stack([r[k] for r in R]) for k in ("hidden", "region", "region_det", "box")}, query=np.array([r["query"] for r in R]), queries=self.queries.astype(np.float32), names=np.array(self.names), scalars=np.array([r["scalars"] for r in R], np.float32),
                            right=np.array([r["right"] for r in R]), key=np.array([(r["id"], r["source"], r["obj"], "") for r in R]), images=np.array(ids), image_logits=np.stack([self.image_logits[i] for i in ids]))
        print(name, len(R), "claims", int(sum(not r["right"] for r in R)), "wrong", len(ids), "images, unaligned captions", getattr(self, "lost", 0), flush=True); self.rows, self.image_logits = [], {}


def ahead(rows, load, bs, workers=8):
    """Batches with their pictures, read a few batches early."""
    with ThreadPoolExecutor(workers) as ex:
        q = []
        for b in range(0, len(rows), bs):
            q.append((rows[b:b + bs], [ex.submit(load, r) for r in rows[b:b + bs]]))
            if len(q) > 4:
                part, f = q.pop(0); yield part, [x.result() for x in f]
        for part, f in q:
            yield part, [x.result() for x in f]


def seeds(*k):
    s = int(np.random.SeedSequence([config.SEED, *k]).generate_state(1)[0]); torch.manual_seed(s); torch.cuda.is_available() and torch.cuda.manual_seed_all(s)


@torch.no_grad()
def captions(part, n, bs, limit):
    dst = OUT / f"u_captions_{part}of{n}{'_limit' * bool(limit)}.json"                          # a trial must never pass for a full part
    if dst.exists():
        return
    from lcr import chair
    from lcr.captioner import Captioner
    X = Reader.__new__(Reader); X.cap = Captioner(decoder_weights=str(config.CACHE / "ckpt" / "decoder_A.pt")); X.metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); out, rows = {}, halves()[1][part::n][:limit]
    for b, (todo, ims) in enumerate(ahead(rows, train_image, bs)):
        seeds(1, part, b)
        with torch.autocast(X.cap.dev.type, torch.float16, enabled=X.cap.dev.type == "cuda"):
            emb = encode(X.cap, ims, bs); beam = X.cap.decode(X.cap.generate(emb)); one = {s: X.sample(emb, 1, **k) for s, k in SAMPLING.items()}
        for k, r in enumerate(todo):
            t = dict(beam=beam[k], n1=one["n1"][k], n2=one["n2"][k]); truth = X.metric.ground_truth(r["objects"], r["captions"]); out[r["id"]] = dict(t, wrong=sum(len(set(X.metric.mentions(c)) - truth - SKIP) for c in t.values()))
        if b % 50 == 0:
            print(b * bs, "/", len(rows), "images with a wrong word", sum(v["wrong"] > 0 for v in out.values()), flush=True)
    cache.save_json(out, dst); print("captions", part, len(out), flush=True)


def kept(caps):
    """All images with a wrong word and a fixed random 15% of the others. -> {image: weight}"""
    ids = sorted(caps); u = np.random.default_rng(2014).random(len(ids)); return {i: 1. if caps[i]["wrong"] else 1 / KEEP for i, x in zip(ids, u) if caps[i]["wrong"] or x < KEEP}


@torch.no_grad()
def features(part, n, bs, limit):
    name = f"u_train_{part}of{n}{'_limit' * bool(limit)}"
    if (OUT / f"{name}.npz").exists():
        return
    caps = cache.load_json(OUT / f"u_captions_{part}of{n}.json"); want = len(halves()[1][part::n])
    if len(caps) != want:
        raise SystemExit(f"captions of part {part}: {len(caps)} images, expected {want}")
    keep = kept(caps); rows = [r for r in halves()[1] if r["id"] in keep][:limit]; X = Reader()
    for b, (todo, ims) in enumerate(ahead(rows, train_image, bs)):
        seeds(2, part, b); emb = encode(X.cap, ims).float(); props = X.det.proposals(ims); many = X.sample(emb, DRAWS, **SAMPLING["n1"])
        for k, r in enumerate(todo):
            X.read(r["id"], {s: caps[r["id"]][s] for s in ("beam", "n1", "n2")}, emb[k:k + 1], props[k], many[k * DRAWS:(k + 1) * DRAWS], X.metric.ground_truth(r["objects"], r["captions"]))
        if b % 25 == 0:
            print(b * bs, "/", len(rows), len(X.rows), flush=True)
    X.store(name)


@torch.no_grad()
def own(splits, bs, limit, draws=50):
    config.require_frozen(*splits); coco.register(); X = Reader()
    for split in splits:
        if (OUT / f"u_{split}.npz").exists():
            continue
        files = {s: P / f"A_{split}{'' if s == 'beam' else '-' + s}_lcr4.json" for s in ("beam", "git", "n1", "n2")}; text = {s: {r["id"]: r["draft"] for r in cache.load_json(f)} for s, f in files.items() if f.exists()}; rows = [coco.row(i) | dict(id=i) for i in sorted(text["beam"])][:limit]
        for b, (todo, ims) in enumerate(ahead(rows, lambda r: data.load_image(r["id"]), bs)):
            seeds(3, int(split[-1]), b, len(split)); emb = encode(X.cap, ims).float(); props = X.det.proposals(ims); many = X.sample(emb, draws, **SAMPLING["n1"])
            for k, r in enumerate(todo):
                X.read(r["id"], {s: t[r["id"]] for s, t in text.items() if r["id"] in t}, emb[k:k + 1], props[k], many[k * draws:(k + 1) * draws], X.metric.ground_truth(r["objects"], r["captions"]))
            if b % 25 == 0:
                print(split, b * bs, "/", len(rows), len(X.rows), flush=True)
        X.store(f"u_{split}" + ("_limit" if limit else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["captions", "features", "own"]); ap.add_argument("--part", type=int, nargs=2, default=(0, 1)); ap.add_argument("--split", nargs="+"); ap.add_argument("--bs", type=int, default=8); ap.add_argument("--limit", type=int); a = ap.parse_args()
    own(a.split, a.bs, a.limit) if a.cmd == "own" else dict(captions=captions, features=features)[a.cmd](*a.part, a.bs, a.limit)
