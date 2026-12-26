"""Is the thing in the picture? A blind reader answers for things that our drafts name on the 500 half-B images that flickr_eye.py keeps for calibration (neither the captioner nor an eye trains on them).

    python explore/flickr/check/thing_reader.py make        # -> output/judge/flickr_check_things/{sheets, key.json}: every thing that no reference says, and one said thing per image
    python explore/flickr/check/thing_reader.py ask         # GPT-6.3 Astra, 5 sheets per call -> labels.json
    python explore/flickr/check/thing_reader.py silence     # -> out/silence.json: how often is an unsaid thing really there
"""
import collections
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import count_things as K
import nouns as N
from lcr import cache, config, data

OUT = config.ROOT / "output/judge/flickr_check_things"; W, H = 780, 640
RULES = """You see sheets of numbered photographs. Under each photograph stands a list of words with letters. For every word answer one question from the photograph alone: is such a thing visible in the picture?
"yes": it is there, also if small, partly hidden or in the background. "no": it is not there (also if a similar thing is there: a jacket is no shirt if no shirt can be seen, a woman is no man, a road is no field). "unclear": the picture does not settle it.
man, woman: a grown person; boy, girl: a child or young teenager. "street" is any road or sidewalk; "dirt" is bare earth or mud; "pants" are long trousers; "ball" and "toy" are meant literally; a word for a sport asks whether that sport is played or its things are seen; "ski", "skateboard", "bicycle" ask for the thing itself.
Read no file and run no command. Answer with the JSON object only: {"1": {"A": "yes", "B": "no"}, ...} with every number and exactly the letters printed for it."""


def held():
    """The 500 calibration images of flickr_eye.halves()."""
    B = data.ids("B"); return [B[i] for i in sorted(np.random.default_rng(415).permutation(len(B))[:500])]


def make():
    from PIL import Image, ImageDraw, ImageFont
    import textwrap
    rng, keep, by = np.random.default_rng(415), set(held()), collections.defaultdict(list)
    for i, n, a, s, w, d in K.claims_of("B"):
        if i in keep:
            by[i].append(dict(thing=n, answer=a, share=s, word=w))
    I = [i for i in sorted(by) if any(c["answer"] != "said" for c in by[i])]; print(len(by), "images with things,", len(I), "with an unsaid one"); I = sorted(I[k] for k in rng.permutation(len(I))[:200]); Q = []
    for i in I:
        q = [c for c in by[i] if c["answer"] != "said"]; s = [c for c in by[i] if c["answer"] == "said"]; q += [s[rng.integers(len(s))]] if s else []; Q.append(dict(id=i, claims=[q[k] for k in rng.permutation(len(q))]))
    Q = [Q[k] for k in rng.permutation(len(Q))]; (OUT / "sheets").mkdir(parents=True, exist_ok=True); font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 27)
    for b in range(0, len(Q), 4):
        sheet = Image.new("RGB", (2 * W, 2 * H), "white"); d = ImageDraw.Draw(sheet)
        for k, q in enumerate(Q[b:b + 4]):
            im = data.load_image(q["id"]); im.thumbnail((W - 12, 520)); x, y = k % 2 * W, k // 2 * H; sheet.paste(im, (x + 6, y + 36)); d.text((x + 6, y + 4), f"#{b + k + 1}", "black", font); d.multiline_text((x + 6, y + 562), "\n".join(textwrap.wrap("   ".join(f"{'ABCDEFGH'[j]}: {c['thing']}" for j, c in enumerate(q["claims"])), 52)), "black", font)
        sheet.save(OUT / "sheets" / f"{b // 4 + 1:02d}.jpg", quality=88)
    cache.save_json(Q, OUT / "key.json"); print(len(Q), "images", sum(len(q["claims"]) for q in Q), "questions", collections.Counter(c["answer"] for q in Q for c in q["claims"]))


def ask(per=5):
    from concurrent.futures import ThreadPoolExecutor
    Q, S = cache.load_json(OUT / "key.json"), sorted((OUT / "sheets").glob("*.jpg")); done = OUT / "parts"; done.mkdir(exist_ok=True); empty = tempfile.mkdtemp()

    def one(b):
        f = done / f"{b:02d}.json"
        if f.exists():
            return
        a, z = b * per * 4 + 1, min((b + 1) * per * 4, len(Q)); im = [x for s in S[b * per:(b + 1) * per] for x in ("-i", str(s))]
        subprocess.run(["codex", "exec", "-m", "gpt-6.3-astra", "-c", "model_reasoning_effort=medium", "-s", "read-only", "--skip-git-repo-check", "-C", empty, "-o", str(f) + ".txt", *im, "-"], input=f"{RULES}\nThe photographs are #{a} to #{z}.", text=True, capture_output=True, timeout=900); t = Path(str(f) + ".txt").read_text(); r = json.loads(t[t.index("{"):t.rindex("}") + 1])
        assert all(set(r[str(n)]) == set("ABCDEFGH"[:len(Q[n - 1]["claims"])]) for n in range(a, z + 1)), b
        cache.save_json({str(n): r[str(n)] for n in range(a, z + 1)}, f); print("part", b, "read", flush=True)
    with ThreadPoolExecutor(5) as p:
        list(p.map(one, range(-(-len(S) // per))))
    L = {k: v for f in sorted(done.glob("*.json")) for k, v in cache.load_json(f).items()}; assert len(L) == len(Q); cache.save_json(L, OUT / "labels.json"); print(len(L), "photographs answered")


def items():
    """[(image, claim with "truth": yes | no | unclear)]"""
    Q, L = cache.load_json(OUT / "key.json"), cache.load_json(OUT / "labels.json"); return [(q["id"], dict(c, truth=L[str(n + 1)]["ABCDEFGH"[j]])) for n, q in enumerate(Q) for j, c in enumerate(q["claims"])]


def silence():
    R, X = {}, items(); T = lambda f: collections.Counter(c["truth"] for _, c in X if f(c))
    for name, f in {**{a: (lambda c, a=a: c["answer"] == a) for a in ("said", "near", "silent", "rival")}, "said by one": lambda c: c["answer"] == "said" and c["share"] < .3, "rival by one or two": lambda c: c["answer"] == "rival" and c["share"] < .5, "rival by three or more": lambda c: c["answer"] == "rival" and c["share"] > .5}.items():
        t = T(f); R[name] = dict(t, really_absent=round(t["no"] / max(t["yes"] + t["no"], 1), 3)); print(name, R[name])
    t = collections.defaultdict(collections.Counter); [t[c["thing"]].update([c["truth"]]) for _, c in X if c["answer"] != "said"]; R["unsaid, by thing"] = {k: dict(v) for k, v in sorted(t.items(), key=lambda x: -sum(x[1].values()))}; print(R["unsaid, by thing"]); cache.save_json(R, N.HERE / "out/silence.json")


if __name__ == "__main__":
    dict(make=make, ask=ask, silence=silence)[sys.argv[1]]()
