"""One pool for every candidate (protocol, "bütün adaylar aynı havuza"): the rewrite at Look's place, the cut and the captioner's 50 captions; Check removes the unbelieved, the frozen captioner ranks the rest.

    python explore/learned/rank_edits.py write fit      # small: log-probability of the two edits given the image -> explore/combined/out/edit_lp_<split>.json
    python explore/learned/rank_edits.py score fit      # CPU
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent / "zoom")]
import eye_law as L  # noqa: E402
import seeing_edits as E  # noqa: E402
from lcr import cache, chair, claims, coco, config, data  # noqa: E402

C, OUT = L.C, L.OUT
SOURCES = dict(fit=("beam", "n1", "n2"), dev=L.SOURCES)


def edited(split):
    """{source|image: record of eye_system.py}"""
    return {f"{src}|{i}": v for src in SOURCES[split] for s in L.SHARDS[split] for i, v in cache.load_json(OUT / f"eye_{s}{L.TAIL[src]}.json")["doubted"].items()}


def write(split):
    import torch
    from draws import log_prob
    from lcr.captioner import Captioner
    from zoom import encode
    coco.register(); config.require_frozen(*L.SHARDS[split]); D, dst = edited(split), OUT / f"edit_lp_{split}.json"; out = cache.load_json(dst) if dst.exists() else {}; cap = Captioner(decoder_weights=str(config.CACHE / "ckpt/decoder_A.pt")); by = {}
    for k, v in D.items():
        by.setdefault(k.split("|")[1], set()).update(t for t in (C.words(v["edits"]["re_look"] or ""), C.words(v["edits"]["cut"] or "")) if t)
    sys.path.insert(0, str(HERE.parent / "combined")); import named; named.fetch(sorted(by))
    with torch.no_grad():
        for n, (i, T) in enumerate(sorted(by.items())):
            if i not in out:
                T = sorted(T); out[i] = dict(zip(T, map(float, log_prob(cap, encode(cap, [data.load_image(i)]).float(), [claims.hyphen(t) + "." for t in T])))) if T else {}
            if n % 60 == 0:
                print(n, "/", len(by), flush=True); cache.save_json(out, dst)
    cache.save_json(out, dst); print("done", len(out))


def rank(draft, word, edits, pool, B, said):
    """The most probable believed caption without the doubted word among all candidates; else what the system does today."""
    home = C.words(draft); ok = [t for t in pool if t and t != home and word not in said(t) and not C.broken(t, home) and all(B(o) >= .5 for o in said(t))]
    return max(ok, key=lambda t: pool[t]) if ok else E.repair(draft, dict(obj=word, cls=None), edits, pool, B, said, True)


def score(split):
    coco.register(); metric, ev, B, memo = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"), L.ev(), E.belief(), {}; said = lambda t: memo.setdefault(t, frozenset(set(metric.mentions(t)) - {"orange"})); D, lp, pools, seen, texts, diff = edited(split), cache.load_json(OUT / f"edit_lp_{split}.json"), cache.load_json(OUT / f"seeing_edits_{split}.json")["pool"], E.S.seen(split), {}, {}
    for src in SOURCES[split]:
        drafts, *_ = L.load(split, src, metric); arm = {a: {} for a in ("loop", "pool", "rank")}; chosen = [0, 0, 0]
        for k, v in D.items():
            s, i = k.split("|")
            if s == src:
                b = lambda o, i=i: B(seen[i, o]); arm["loop"][i] = v["text"]["loop"]; arm["pool"][i] = E.repair(drafts[i], dict(obj=v["word"], cls=None), {}, pools[i], b, said, True); arm["rank"][i] = rank(drafts[i], v["word"], v["edits"], pools[i] | lp[i], b, said); chosen[0 if arm["rank"][i] == C.words(v["edits"]["re_look"] or "") else 1 if arm["rank"][i] == C.words(v["edits"]["cut"] or "") else 2] += 1; texts[f"{split}|{k}"] = dict(draft=drafts[i], **{a: arm[a][i] for a in arm})
        man = {i: coco.row(i) for i in drafts}; U = {}
        for a, c in arm.items():
            m = ev(drafts | c, drafts, man, metric); s = m.sum(0); U[a] = C.utility(m); keep = np.mean([len(set(c[i].split()) & set(drafts[i].split())) / len(set(drafts[i].split())) for i in c]); print(split, src, a, dict(U=round(float(U[a].mean()), 2), removed=[int(s[7]), int(s[8])], added=[int(s[9]), int(s[10])], CIDEr=round(float(m[:, 0].mean()), 4), words_kept=round(float(keep), 2)))
        print("   rank took: rewrite, cut, pool", chosen)
        for n, i in enumerate(drafts):
            diff.setdefault(i, []).append([U["rank"][n] - U["loop"][n], U["rank"][n] - U["pool"][n]])
    v = np.array([np.mean(x, 0) for x in diff.values()]); b = np.random.default_rng(415).integers(0, len(v), (3000, len(v))); print("rank - loop, rank - pool:", v.mean(0).round(3), np.quantile(v[b].mean(1), [.025, .975], axis=0).round(3).tolist()); cache.save_json(texts, OUT / f"rank_texts_{split}.json")


if __name__ == "__main__":
    dict(write=write, score=score)[sys.argv[1]](sys.argv[2])
