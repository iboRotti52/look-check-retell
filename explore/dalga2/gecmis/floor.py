"""Drop-in for lcr_rows.rows: an object repair must also hold no verb that the action Check disbelieves (?verb < .2, the floor of verb_system.py). CPU; stored candidates; no new model run.
    python floor.py        # reproduces tmp/floor_texts.json on cocodev
Every row whose repair comes from the ordered candidates gets the same floor (system, elsewhere, no_look, pool, no_action, twice); onepool, cut, raw, rand and words keep their own rule."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / "explore/roots/eylem_sayi"), str(ROOT / "explore/learned")]
import lcr_rows as R  # noqa: E402
import spelling  # noqa: E402
import verb_system as VS  # noqa: E402
from lcr import cache, chair, coco, config  # noqa: E402
from once import once  # noqa: E402
Y = R.Y; EDITS = dict(system=("re_look", "cut"), elsewhere=("re_else", "cut"), no_look=("", "cut"), pool=("", ""), no_action=("re_look", "cut"), twice=("re_look", "cut"))
def rows(stem):
    out = R.rows(stem); im = stem.split("-")[0]; D = cache.load_json(Y.OUT / f"sys_{stem}.json")["doubted"]; eye, metric, B = VS.Eye(im), chair.Chair.load(coco.ROOT / "chair_synonyms.txt"), Y.E.belief(); words = spelling.lexicon(); real = lambda t: spelling.broken(t, words) is None
    z = np.load(config.CACHE / "learned" / f"tag_{im}.npz"); seen = {str(i): dict(zip(map(str, z["names"]), map(float, v))) for i, v in zip(z["ids"], z["logits"])}; memo = {}; said = lambda t: memo.setdefault(t, frozenset(set(metric.mentions(t)) - {"orange"})); ok = lambda i, t: all((p := eye.true(i, a["lemma"])) is None or p >= VS.LOW for a in VS.W.actions(t))
    for i, v in D.items():
        home, n = out["words"][i], Y.C.words
        for a, (x, y) in EDITS.items():
            now = n(out[a][i])
            if now == n(home) or ok(i, now): continue
            e = [t if (t := v["edits"].get(k, "")) and ok(i, t) else "" for k in (x, y)]; new = Y.first(home, v["word"], {t: p for t, p in v["pool"].items() if ok(i, t)}, e, lambda o: B(seen[i][o]), said, real)
            if n(new) != n(home): out[a][i] = new if a == "twice" else once(new)
    return out
if __name__ == "__main__":
    coco.register(); S = json.load(open(HERE / "tmp/floor_texts.json")); T = {}
    for s in ("cocodev0", "cocodev1", "cocodev0-git", "cocodev1-git"):
        a, b = R.rows(s), rows(s); T |= {f"{'GIT' if 'git' in s else 'beam'}|{i}": dict(LCR=Y.C.words(a["system"][i]), floor=Y.C.words(t)) for i, t in b["system"].items() if Y.C.words(t) != Y.C.words(a["system"][i])}; print(s, {k: sum(a[k][i] != b[k][i] for i in a[k]) for k in a})
    print("same as the judged texts:", T == S)
