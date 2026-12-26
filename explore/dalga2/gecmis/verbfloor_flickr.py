"""Re-test F on Flickr8k validation, files of output/reh_exam -> tmp/floor_flickr_texts.json, floor_flickr.json. CPU."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; REH = ROOT / "output/reh_exam"; sys.path.insert(0, str(ROOT / "explore/genel/ilk_ilkeler"))
import say as SAY  # noqa: E402
from pool import metric, norm, cache, B, W, spelling  # noqa: E402
from once import once  # noqa: E402
Y, VS = SAY.Y, SAY.VS; Y.OUT, Y.P = REH / "explore/combined/out", REH / "data/cache/pipeline"; load = np.load; DST = REH / "data/cache/learned/rival/doubted_validation.npz"
class Files:
    def load(self, f): return load(DST)
    def __getattr__(self, k): return getattr(np, k)
VS.np = Files(); eye = VS.Eye("validation"); z = load(REH / "data/cache/learned/tag_validation.npz"); seen = {str(i): dict(zip(map(str, z["names"]), map(float, v))) for i, v in zip(z["ids"], z["logits"])}
WORDS = spelling.lexicon(); real = lambda t: spelling.broken(t, WORDS) is None; memo = {}; said = lambda t: memo.setdefault(t, frozenset(set(metric.mentions(t)) - {"orange"})); S, R = {}, {}
ok = lambda i, t: all((p := eye.true(i, a["lemma"])) is None or p >= VS.LOW for a in W.actions(t))
for s in ("validation", "validation-git"):
    rows = SAY.R.rows(s); D = cache.load_json(Y.OUT / f"sys_{s}.json")["doubted"]; c = R.setdefault(s, dict(object_repairs=0, same_check=0, verb_disbelieved=0, changed=0))
    for i, v in D.items():
        home, now = rows["words"][i], norm(rows["system"][i])
        if v["text"]["system"] == Y.C.words(home): continue
        b = lambda x: B(seen[i][x]); go = lambda e, p: Y.first(home, v["word"], p, (e["re_look"], e["cut"]), b, said, real); c["object_repairs"] += 1; c["same_check"] += go(v["edits"], v["pool"]) == v["text"]["system"]
        if ok(i, now): continue
        c["verb_disbelieved"] += 1; new = once(go({k: t if t and ok(i, t) else "" for k, t in v["edits"].items()}, {t: p for t, p in v["pool"].items() if ok(i, t)}))
        if new and new not in (now, Y.C.words(home)): c["changed"] += 1; S[f"{'GIT' if 'git' in s else 'beam'}|{i}"] = dict(LCR=now, floor=new); print(s, i, v["word"], [(a["lemma"], round(eye.true(i, a["lemma"]) or -1, 2)) for a in W.actions(now)], "|", now, "=>", new)
print(R); cache.save_json(R, HERE / "floor_flickr.json"); cache.save_json(S, HERE / "tmp/floor_flickr_texts.json")
