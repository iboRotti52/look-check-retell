"""Adds to tmp/need.json the images that only the word eye doubts (objects). -> also tmp/one_doubts.json {stem: {image: [object, P]}}"""
from one_eye import *
t = cache.load_json(HERE / "one_eye.json")["belief"]; have = set(cache.load_json(HERE / "tmp/need.json")); out = {}
for s in ("cocodev0", "cocodev1", "cocodev0-git", "cocodev1-git"):
    E = One(s.split("-")[0]); caps = R.Y.captions(s)["words"]; out[s] = {}
    for i, c in caps.items():
        q = [(1 / (1 + math.exp(-(t[0] * lg(E.share(i, o)) + t[1]))), o) for o in set(metric.mentions(c)) - {"orange"} if o in E.names]
        if q and min(q)[0] < .5: out[s][i] = [min(q)[1], round(min(q)[0], 3)]
    for u in ("", "-git"): have |= set(cache.load_json(R.Y.OUT / f"sys_{s.split('-')[0]}{u}.json")["doubted"])
new = sorted({i for d in out.values() for i in d} - have); print({s: len(d) for s, d in out.items()}, "new images", len(new)); cache.save_json(out, HERE / "tmp/one_doubts.json"); cache.save_json(sorted({*cache.load_json(HERE / "tmp/need.json"), *new}), HERE / "tmp/need.json")
