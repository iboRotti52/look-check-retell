import sys; sys.path[:0]=["explore/learned","."]
import judge_distinct as J; from lcr import cache, config
from pathlib import Path
tag=sys.argv[1]; o=config.ROOT/"output/judge"/tag; q,l=cache.load_json(o/"key.json"),cache.load_json(o/"labels.json"); R=J.tally(q["items"],l,q["arms"]); [print(k,v) for k,v in R.items()]; cache.save_json(R,Path("explore/genel/ilk_ilkeler")/f"judge_{tag}.json")
for n,k in enumerate(q["items"]):
    a,b=[l[str(n+1)][k["letters"][x]] for x in q["arms"][-2:]]
    if a["score"]!=b["score"]: print(b["score"]-a["score"],"|",k[q["arms"][-2]],"|",k[q["arms"][-1]], "| absent" if b["absent"] else "")
