"""The word and action eye, continued on Flickr8k (protocol, "Kelime ve eylem gözü Flickr8k'nın cümleleriyle devam ederse"): rival/tagger.pt, taught by COCO's captions, goes on with the captions of 5,500 Flickr8k training pictures. Same words, same questions.

    python explore/learned/home_words.py train                       # GPU, resumes -> data/cache/learned/own/words/tagger.pt; first the eye as it is, then the continued one, on the 500 pictures left out
    python explore/learned/home_words.py apply --split validation    # -> data/cache/learned/own/words/tag_<split>.npz
    python explore/learned/home_words.py verbs --split validation    # the action step with this eye -> explore/combined/out/own_words/verb_<stem>.json
    python explore/learned/home_words.py exam                        # CPU: both eyes against the captions of the 500 pictures -> home_words.json
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(ROOT / d) for d in ("explore/flickr/check", "explore/roots/eylem_sayi", "explore/learned", "scripts", "")]
import rivaleye as R  # noqa: E402
import tagger as T  # noqa: E402
import wordeye as M  # noqa: E402
from lcr import cache, chair, coco, config, data  # noqa: E402

OUT, EPOCHS, BS, WORKERS, LR = config.CACHE / "learned/own/words", 2, 24, 8, 1e-4


def split_ids():
    B = data.ids("B"); held = [B[i] for i in sorted(np.random.default_rng(415).permutation(len(B))[:500])]; out = set(held); return [i for h in "AB" for i in data.ids(h) if i not in out], held      # thing_reader.held()


def targets(ids):
    """(share of the captions with each word, target and weight of each "?verb")"""
    N = R.names(); words, verbs = [n for n in N if n[0] != "?"], [n[1:] for n in N if n[0] == "?"]; assert N == words + ["?" + v for v in verbs]; at = {w: k for k, w in enumerate(words)}; Y = np.zeros((len(ids), len(words)), np.float32); A = []
    for n, i in enumerate(ids):
        c = data.references(i); A.append(R.answers(c, verbs))
        for t in c:
            Y[n, [at[w] for w in M.words(t) if w in at]] += 1 / len(c)
    return Y, *(np.array([a[k] for a in A], np.float32) for k in (0, 1))


def install():
    """tagger.py on these pictures, from the weights of the eye as it is"""
    import claim_features
    import torch
    R.install(); fresh = T.build; OUT.mkdir(parents=True, exist_ok=True); T.OUT = T.HERE = OUT; claim_features.train_image = lambda r: data.load_image(r["id"])

    def build():
        z = torch.load(R.STORE / "tagger.pt", map_location="cpu", weights_only=True); m = fresh(); q = m.load_state_dict({n: p.float() for n, p in z["model"].items()}, strict=False); assert not q.unexpected_keys and set(z["model"]) == set(m.trained()) and z["names"] == R.names(); return m

    def labels(metric=None):
        fit, held = split_ids(); Y, t, w = targets(fit); Yh, th, _ = targets(held); print(len(fit), "pictures,", int((w > 0).any(1).sum()), "with an action asked", flush=True)
        return [dict(id=i) for i in fit], np.hstack([Y, t + 2 * (1 + np.rint(100 * w))]).astype(np.float32), [dict(id=i) for i in held], np.hstack([Yh, (th > .5) * 1.]).astype(np.float32)
    T.build, T.rows_and_labels = build, labels


def look(model, dev, ids):
    import torch
    return T.predict(model, torch.utils.data.DataLoader(T.Images(ids, data.load_image, model.vision.config.image_size), 2 * BS, num_workers=WORKERS), dev, mirror=True)


def exam():
    """Both eyes on the pictures left out, by what the five people write."""
    fit, held = split_ids(); Y, t, w = targets(held); n = Y.shape[1]; P = {a: 1 / (1 + np.exp(-np.load(OUT / f"held_{a}.npz")["logits"].astype(np.float64))) for a in ("before", "after")}; bce = lambda p, y: -(y * np.log(np.clip(p, 1e-7, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-7, 1))); q = np.random.default_rng(415).multinomial(len(held), np.full(len(held), 1 / len(held)), 2000).astype(float)

    def auc(p, k):                                           # k: how often each picture is drawn
        m = w >= .4; s, y, g = p[m], t[m] > .5, np.nonzero(m)[0]; o = np.argsort(s, kind="stable"); y, u = y[o], k[g[o]]; pos, neg = u * y, u * ~y; return float((pos * (np.cumsum(neg) - neg / 2)).sum() / (pos.sum() * neg.sum()))
    one = np.ones(len(held)); R_ = {}
    for name, f in dict(action_log_loss=lambda a, k: float((bce(P[a][:, n:], t) * w * k[:, None]).sum() / (w * k[:, None]).sum()), action_auroc=lambda a, k: auc(P[a][:, n:], k), word_log_loss=lambda a, k: float((bce(P[a][:, :n], Y).mean(1) * k).sum() / k.sum())).items():
        d = [f("after", k) - f("before", k) for k in q]; R_[name] = r = dict(before=round(f("before", one), 5), after=round(f("after", one), 5), difference95=np.quantile(d, [.025, .975]).round(5).tolist()); print(name, r)
    R_["gate"] = bool(R_["action_log_loss"]["difference95"][1] < 0 and R_["action_auroc"]["difference95"][0] > 0); R_["asked"] = int((w >= .4).sum()); print("GATE", R_["gate"], "asked cells", R_["asked"]); cache.save_json(R_, HERE / "home_words.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["train", "apply", "verbs", "exam"]); ap.add_argument("--split"); a = ap.parse_args(); coco.register()
    if a.split:
        config.require_frozen(a.split)
    if a.cmd == "exam":
        exam()
    elif a.cmd == "verbs":
        import verb_system as VS
        d = VS.Y.OUT / "own_words"; d.mkdir(parents=True, exist_ok=True); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); W = VS.Y.Writer(); [VS.run(s, W, metric, VS.Y.E.belief(), False, "own/words", d) for s in (a.split, f"{a.split}-git")]
    else:
        import torch
        install(); dev = config.device()
        if a.cmd == "train":
            held = split_ids()[1]; f = OUT / "held_before.npz"; f.exists() or np.savez_compressed(f, ids=np.array(held), logits=look(T.build().to(dev), dev, held)); torch.cuda.is_available() and torch.cuda.empty_cache(); T.train(EPOCHS, BS, WORKERS, LR); np.savez_compressed(OUT / "held_after.npz", ids=np.array(held), logits=look(T.load(dev)[0], dev, held)); exam()
        else:
            T.apply([a.split], 2 * BS, WORKERS)
