"""LVIS val annotations (dense, federated) on dev/cocofit images: are the words COCO calls wrong really absent? Also dev edits under apply vs cascade."""
import json, re, sys, zipfile, collections; sys.path[:0] = [".", "explore/redteam", "scripts", "explore/combined"]
import d1_recompute as D
from d1_recompute import J, P, ment, TR, DEV, FIT
z = zipfile.ZipFile("data/coco/lvis_v1_val.json.zip"); raw = z.read(z.namelist()[0]); raw = re.sub(rb'"segmentation": ?\[\[.*?\]\]', b'"s":0', raw)
i0 = raw.index(b'"annotations"'); L = json.loads(raw); del raw
cat = {c["id"]: c for c in L["categories"]}; ALL = {**DEV, **FIT}; want = {r["image_id"]: i for i, r in ALL.items() if r["in_lvis_val"]}
pos, neg = collections.defaultdict(set), {}
def coco_names(c):
    out = set()
    for s in c["synonyms"]:
        m = ment(re.sub(r"_\(.*?\)", "", s).replace("_", " ")); out |= set(m[-1:])
    return out
NM = {c: coco_names(x) for c, x in cat.items()}; NM = {c: v | ({"dining table"} if "table" in cat[c]["name"].split("_") or cat[c]["name"] in ("coffee_table", "dining_table", "kitchen_table", "table") else set()) for c, v in NM.items()}
raw_pos = collections.defaultdict(set)
for a in L["annotations"]:
    if a["image_id"] in want: pos[want[a["image_id"]]] |= NM[a["category_id"]]; raw_pos[want[a["image_id"]]].add(cat[a["category_id"]]["name"])
for im in L["images"]:
    if im["id"] in want: neg[want[im["id"]]] = set().union(*[NM[c] for c in im["neg_category_ids"]], set())
def judge(name, cap0):
    c = collections.Counter(); ex = []
    for i, t in cap0.items():
        if i in neg:
            for o in set(ment(t)) - TR[i]:
                k = "present in LVIS" if o in pos[i] else "verified absent" if o in neg[i] else "not annotated either way"; c[k] += 1; ex.append((o, k))
    print(name, dict(c), collections.Counter(ex).most_common(12))
G = J(P + "lcr_external_git_captions.json"); B = {r["id"]: r["draft"] for s in ("cocodev0", "cocodev1", "cocofit0", "cocofit1", "cocofit2") for r in J(P + f"A_{s}_lcr4.json")}
judge("BLIP drafts, COCO-wrong mentions (dev + cocofit)", B); judge("GIT drafts, COCO-wrong mentions (dev)", G["drafts"])
S = {i: t for i, t in B.items()}; S |= D.load("coco_eval_cocodev{}_LCR.json"); S |= {x["id"]: x["plus_guard"] for x in J("explore/combined/edits.json")}
for n, d, s in (("BLIP", B, S), ("GIT", G["drafts"], G["LCR"])):
    c = collections.Counter()
    for i in d:
        if i in neg:
            for o in set(ment(d[i])) - set(ment(s[i])) - TR[i]: c["present in LVIS" if o in pos[i] else "verified absent" if o in neg[i] else "not annotated either way"] += 1
    print(n, "objects LCR removed as wrong, on LVIS images:", dict(c))
