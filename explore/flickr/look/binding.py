"""Step 4: does the garment's place lie on the person's place? B drafts. CPU. -> binding.json, tmp/flag (sheets)"""
from swap import *
PEOPLE = "man woman boy girl child person baby player lady guy kid men women people children boys girls".split()


def pq():
    f = HERE / "tmp/person_queries.npz"
    if not f.exists():
        import torch; from transformers import Owlv2ForObjectDetection, Owlv2Processor
        P = Owlv2Processor.from_pretrained(config.OWL_NAME, local_files_only=True); M = Owlv2ForObjectDetection.from_pretrained(config.OWL_NAME, local_files_only=True).eval(); e = P(text=[f"a photo of a {w}" for w in PEOPLE], return_tensors="pt", padding="max_length")
        with torch.no_grad(): q = M.owlv2.text_projection(M.owlv2.text_model(input_ids=e["input_ids"], attention_mask=e["attention_mask"]).pooler_output)
        np.savez(f, v=(q / q.norm(dim=-1, keepdim=True)).numpy())
    return dict(zip(PEOPLE, np.load(f)["v"]))


def inside(g, P):
    lt, rb = np.maximum(g[:2], P[:2]), np.minimum(g[2:], P[2:]); return float(np.clip(rb - lt, 0, None).prod() / max((g[2:] - g[:2]).prod(), 1e-6))


if __name__ == "__main__":
    Q = {**queries(), **pq()}; owl = cache.OwlCache("train"); D = pickle.load(open(HERE / "tmp/maps_draft_B.pkl", "rb")); at = lambda m, k: norm(m["att"][m["pos"][k] - 1]); T = []
    for d in pickle.load(open(HERE / "tmp/drafts_B.pkl", "rb")):
        if d["kind"] == "dog": continue
        ws = claims.words(d["draft"]); b = [k for k in range(d["ci"]) if ws[k] in PEOPLE]; m = D[d["id"], d["draft"]]
        if not b: continue
        w = ws[b[-1]]; S = Scene(owl[data.parse_id(d["id"])[1]], Q); lp = S.logit(w); near = lp >= lp.max() - 3; lk = np.where(near, look.region_score(at(m, b[-1]), S.b, S.obj), -1e9); P = dict(look=S.b[lk.argmax()], detector=S.b[lp.argmax()]); bx = {k: np.array(v) for k, v in d["box"].items()}
        s = dict(look_colour=inside(bx["look_colour+det"], P["look"]), look_noun=inside(bx["look_own_noun+det"], P["look"]), detector=inside(bx["detector_phrase"], P["detector"]), look_garment_det_person=inside(bx["look_own_noun+det"], P["detector"])); T.append(dict(d, s=s, person=w, pbox={k: v.tolist() for k, v in P.items()}))
    lab = json.load(open(HERE / "tmp/read/labels.json")); key = json.load(open(HERE / "tmp/read/key.json")); by = {(t["id"], t["ci"]): t for t in T}; mine = {25, 35, 152, 49, 88, 126, 157}; R = dict(drafts=len(T)); rd = [(n, by.get((k["id"], k["ci"]))) for n, k in enumerate(key, 1)]
    for name, bad, ok in (("astra", lambda n: lab[str(n)] in "SCN", lambda n: lab[str(n)] in "TSCN"), ("clear", lambda n: n in mine, lambda n: lab[str(n)] == "T" or n in mine)):
        K = [(t, not bad(n)) for n, t in rd if t and ok(n)]; y = np.array([int(v) for _, v in K]); ids = [t["id"] for t, _ in K]; s = {k: np.array([t["s"][k] for t, _ in K]) for k in K[0][0]["s"]}; R[name] = dict(n=len(y), bad=int((1 - y).sum()), auc={k: boot(lambda i, k=k: auc(y[i], v[i]) if (v := s[k]) is not None else 0, ids) for k in s}, gap=boot(lambda i: auc(y[i], s["look_noun"][i]) - auc(y[i], s["detector"][i]), ids))
    seen = {(k["id"]) for k in key}; F = sorted([t for t in T if t["people"] >= 2 and t["id"] not in seen], key=lambda t: t["s"]["look_noun"]); R["pool"] = len(F); R["below_.5"] = sum(t["s"]["look_noun"] < .5 for t in F); json.dump(R, open(HERE / "binding.json", "w"), indent=1); print(json.dumps(R, indent=1)); json.dump(F[:40], open(HERE / "tmp/flag.json", "w"))
    c = [(lab[str(n)], t["said"], t["best"]["look_colour"], t["best"]["look_own_noun"], {k: round(v, 2) for k, v in t["s"].items()}, t["draft"]) for n, t in rd if t and (n in mine or lab[str(n)] in "SCN")]; [print(x) for x in c]
