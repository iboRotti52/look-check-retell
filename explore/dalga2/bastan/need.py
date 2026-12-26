"""Images whose 50 own captions are not stored but that the one-repair system needs: drafts with a non-word or a doubted action. -> tmp/need.json"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / "explore/genel/ilk_ilkeler")]
from pool import *
HERE = Path(__file__).resolve().parent      # pool.py has a HERE of its own
from lcr import data
N = {}
for s in ("cocodev0", "cocodev1", "cocodev0-git", "cocodev1-git"):
    D, V = cache.load_json(R.Y.OUT / f"sys_{s}.json"), cache.load_json(R.Y.OUT / f"verb_{s}.json"); have = set().union(*(cache.load_json(R.Y.OUT / f"sys_{s.split('-')[0]}{t}.json")["doubted"] for t in ("", "-git")))
    for i in {*D["spelt"], *V} - have: N.setdefault(i, []).append(s)
miss = []
for i in N:
    try: data.load_image(i)
    except Exception as e: miss.append((i, repr(e)[:80]))
print(len(N), "images need a pool; pictures missing on this Mac:", len(miss), miss[:2]); cache.save_json(sorted(N), HERE / "tmp/need.json")
