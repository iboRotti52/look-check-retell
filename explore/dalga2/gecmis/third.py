"""Re-test C: repaired sentences of the third eye (LVIS) on cocodev finals, thing_system.py unchanged, its output kept in this folder.
    python third.py run         # Mac GPU behind the lock (33 captions) -> tmp/thing_<stem>.json; finished stems are kept
    python third.py texts       # CPU -> tmp/third_texts.json"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "explore/learned"), str(ROOT / "explore/combined")]
import thing_system as T  # noqa: E402
from lcr import cache, chair, coco  # noqa: E402
STEMS = ("cocodev0", "cocodev1", "cocodev0-git", "cocodev1-git"); coco.register()
if sys.argv[1] == "run":
    save = cache.save_json; T.cache.save_json = lambda o, p, *a: save(o, HERE / "tmp" / Path(p).name, *a); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); w = T.Y.Writer()
    for s in STEMS:
        if not (HERE / f"tmp/thing_{s}.json").exists(): T.run(s, w, metric, T.Y.E.belief(), .5, False)
else:
    from once import once
    F = json.load(open(HERE / "tmp/finals.json")); S = {}
    for s in STEMS:
        for i, v in json.load(open(HERE / f"tmp/thing_{s}.json")).items():
            now = T.Y.C.words(F[s]["system"][i]); S[f"{'GIT' if 'git' in s else 'beam'}|{i}"] = dict(LCR=now, **{a: once(v[a]) if v[a] else now for a in ("cut", "go", "own")}); print(s, i, v["word"], v["p"], S[f"{'GIT' if 'git' in s else 'beam'}|{i}"])
    S = {k: v for k, v in S.items() if len(set(v.values())) > 1}; cache.save_json(S, HERE / "tmp/third_texts.json"); print(len(S), {a: sum(v[a] != v["LCR"] for v in S.values()) for a in ("cut", "go", "own")})
