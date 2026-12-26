"""How often is a thing there that five people do not mention? Answered by COCO's boxes, not by a judge: object claims of our own drafts on cocofit + cocodev that none of the five captions names. CPU -> out/silence_coco.json"""
import nouns as N
from lcr import cache, chair, coco, config

coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); R = {}
for tail in ("", "-git"):
    n = dict(claims=0, unsaid=0, unsaid_but_there=0, rival_said=0, rival_said_but_there=0); from lcr.naming import GROUPS
    for s in ("cocofit0", "cocofit1", "cocofit2", "cocodev0", "cocodev1"):
        f = config.CACHE / f"pipeline/A_{s}{tail}_lcr4.json"
        for r in cache.load_json(f) if f.exists() else ():
            m = coco.row(r["id"]); said, there = {o for c in m["captions"] for o in metric.mentions(c)}, {metric.node[c] for c in m["objects"]}
            for o in set(metric.mentions(r["draft"])) - {"orange"}:
                n["claims"] += 1
                if o not in said:
                    n["unsaid"] += 1; n["unsaid_but_there"] += o in there; g = next((set(v) for v in GROUPS.values() if o in v), set()) - {o}
                    if g & said:
                        n["rival_said"] += 1; n["rival_said_but_there"] += o in there
    R["ours" if not tail else "git (cocodev)"] = n; print(tail, n)
cache.save_json(R, N.HERE / "out/silence_coco.json")
