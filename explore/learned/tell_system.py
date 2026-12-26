"""Tell the captioner what the doubted object really is (protocol, "Doğru adı söyle"). No label is read. GPU, after eye_system.py.

    python explore/learned/tell_system.py --stems cocofit0 ...      # -> explore/combined/out/tell_<stem>.json; resumes
The draft stays up to the doubted noun, the eye's name for a believed object of the same kind takes its place, the captioner writes on. Several such objects: the detector's best one at Look's place.
"""
import argparse

import numpy as np

import eye_system as Y
from lcr import cache, chair, claims, coco, config, naming


def kin(o, have, seen, kinds, B):
    """Believed objects of the same kind that the draft does not name, most believed first."""
    return [n for _, n in sorted(((B(x), n) for n, x in seen.items() if n not in have and kinds.get(n) == kinds.get(o) and B(x) >= .5), reverse=True)]


def passes(t, draft, o, seen, metric, B, words):
    """Check on the new caption: the doubted object is gone, every object is believed, every word is one."""
    said = set(metric.mentions(t)) - {"orange"}; home = Y.C.words(draft); return bool(o not in said and t != home and all(B(seen[x]) >= .5 for x in said) and not Y.C.broken(t, home) and Y.spelling.broken(t, words) is None)


def run(stem, w, metric, B, kinds):
    import torch
    import zoomed as Z
    from draws import log_prob
    from offlist_extract import positions
    from lcr import look, look_v4
    from lcr.region_evidence import candidates, proposal_logits
    images = stem.split("-")[0]; dst = Y.OUT / f"tell_{stem}.json"
    if dst.exists():
        return
    z = np.load(config.CACHE / "learned" / f"tag_{images}.npz"); names = list(map(str, z["names"])); seen = {str(i): dict(zip(names, map(float, v))) for i, v in zip(z["ids"], z["logits"])}; D = cache.load_json(Y.OUT / f"sys_{stem}.json"); base = Y.captions(stem)["words"]; cap, out = w.cap, {}; q = w.X.det.text_embeddings([naming.WORD.get(n, n) for n in names])
    for i, v in D["doubted"].items():
        text, o = base[i], v["word"]; ws = claims.words(text); at = positions(metric, ws).get(o); K = kin(o, set(metric.mentions(text)), seen[i], kinds, B)
        if at is None or not K:
            continue
        with torch.no_grad():
            im, full = w.image(i); chosen = K[0]
            if len(K) > 1 and v["box"]:
                prop = w.X.det.proposals([im])[0]; r = int(np.abs(np.asarray(prop["boxes"]) - np.array(v["box"])).sum(1).argmin()); lg = np.asarray(proposal_logits(prop, q))[r]; chosen = max(K, key=lambda n: lg[names.index(n)])
            say = lambda n: Y.C.words(Z.finish(cap, full, [[cap.bos, *cap.tok(claims.hyphen(" ".join(naming.prefix(ws, at, n))), add_special_tokens=False)["input_ids"]]])[0]); T = {n: say(n) for n in dict.fromkeys([chosen, K[0]])}
        out[i] = dict(word=o, kin=K, chosen=chosen, texts=T, ok=passes(T[chosen], text, o, seen[i], metric, B, w.words), ok_top=passes(T[K[0]], text, o, seen[i], metric, B, w.words))
    cache.save_json(out, dst); print(stem, len(D["doubted"]), "doubted,", len(out), "with a name,", sum(v["ok"] for v in out.values()), "pass Check,", sum(len(v["kin"]) > 1 for v in out.values()), "with a choice for Look", flush=True)


def captions(stem, top=False):
    """The system with the told name first. top: always the most believed name instead of the one at Look's place."""
    T = cache.load_json(Y.OUT / f"tell_{stem}.json"); return Y.captions(stem)["system"] | {i: v["texts"][v["kin"][0] if top else v["chosen"]] for i, v in T.items() if v["ok_top" if top else "ok"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stems", nargs="+", required=True); a = ap.parse_args(); config.require_frozen(*(s.split("-")[0] for s in a.stems)); coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); w = Y.Writer()
    for s in a.stems:
        run(s, w, metric, Y.E.belief(), cache.load_json(coco.ROOT / "kinds.json"))
