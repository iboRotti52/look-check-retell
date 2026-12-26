"""What does the captioner get wrong on Flickr8k, and what would version 1 learn from it? From the counts and the blind reader. CPU -> out/errors.json"""
import collections

import count_things as K
import nouns as N
import thing_reader as X
from lcr import cache, chair, coco, data

coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); E = X.items(); R = {}; inside = lambda c: bool(set(metric.mentions(c["word"])) - {"orange"}); person = {"man", "woman", "boy", "girl"}; no = [c for _, c in E if c["truth"] == "no" and c["answer"] != "said"]; T = lambda q: dict(collections.Counter(c["truth"] for c in q))
R["really absent among the unsaid"] = dict(all=len(no), a_person_word=sum(c["thing"] in person for c in no), another_COCO_object=sum(inside(c) and c["thing"] not in person for c in no), outside_COCO=sum(not inside(c) for c in no), by_answer=dict(collections.Counter(c["answer"] for c in no)), things=dict(collections.Counter(c["thing"] for c in no)))
q = [c for i, c in E if inside(c) and c["thing"] not in person and not set(metric.mentions(c["word"])) & {o for t in data.references(i) for o in metric.mentions(t)}]; R["version 1 calls these absent (COCO objects, no person word) when it learns and calibrates"] = T(q)
A = collections.Counter(a for _, _, a, *_ in K.claims_of("B")); n = sum(A.values()); absent = {k: v["really_absent"] for k, v in cache.load_json(N.HERE / "out/silence.json").items() if k in A}; wrong = {k: round(A[k] * absent[k]) for k in ("near", "silent", "rival")}; R["half B, estimate"] = dict(claims=n, unsaid=n - A["said"], really_wrong_and_unsaid=wrong, share_of_claims=round(sum(wrong.values()) / n, 3), rival_share_of_the_wrong=round(wrong["rival"] / sum(wrong.values()), 2)); [print(k, v) for k, v in R.items()]; cache.save_json(R, N.HERE / "out/errors.json")
