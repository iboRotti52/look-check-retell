"""Re-test F: object repairs whose new caption holds a verb the action Check disbelieves -> tmp/floor_texts.json, floor.json. CPU, stored candidates."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path.insert(0, str(ROOT / "explore/genel/ilk_ilkeler"))
import say as SAY  # noqa: E402
from pool import metric, norm, coco, cache, config, B, W, spelling  # noqa: E402
Y, VS = SAY.Y, SAY.VS; F = json.load(open(HERE / "tmp/finals.json")); from once import once  # noqa: E402
WORDS = spelling.lexicon(); real = lambda t: spelling.broken(t, WORDS) is None; S, R = {}, {}; memo = {}; said = lambda t: memo.setdefault(t, frozenset(set(metric.mentions(t)) - {"orange"}))
for s in F:
    im = s.split("-")[0]; eye = VS.Eye(im); z = np.load(config.CACHE / "learned" / f"tag_{im}.npz"); seen = {str(i): dict(zip(map(str, z["names"]), map(float, v))) for i, v in zip(z["ids"], z["logits"])}; D = cache.load_json(Y.OUT / f"sys_{s}.json")["doubted"]; c = R.setdefault("GIT" if "git" in s else "beam", dict(object_repairs=0, verb_disbelieved=0, changed=0, same_check=0))
    ok = lambda i, t: all((p := eye.true(i, a["lemma"])) is None or p >= VS.LOW for a in W.actions(t))
    for i, v in D.items():
        now = norm(F[s]["system"][i]); home = F[s]["words"][i]
        if v["text"]["system"] == Y.C.words(home): continue
        c["object_repairs"] += 1; b = lambda x: B(seen[i][x]); go = lambda e, p: Y.first(home, v["word"], p, (e["re_look"], e["cut"]), b, said, real); c["same_check"] += go(v["edits"], v["pool"]) == v["text"]["system"]
        if ok(i, now): continue
        c["verb_disbelieved"] += 1; e = {k: t if t and ok(i, t) else "" for k, t in v["edits"].items()}; new = once(go(e, {t: p for t, p in v["pool"].items() if ok(i, t)}))
        if new and new != now and new != Y.C.words(home): c["changed"] += 1; S[f"{'GIT' if 'git' in s else 'beam'}|{i}"] = dict(LCR=now, floor=new); print(s, i, v["word"], [(a["lemma"], round(eye.true(i, a["lemma"]) or -1, 2)) for a in W.actions(now)], "|", now, "=>", new)
print(R); cache.save_json(R, HERE / "floor.json"); cache.save_json(S, HERE / "tmp/floor_texts.json")
