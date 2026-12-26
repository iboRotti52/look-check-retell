"""Step 1 (human captions, human boxes): does Look know WHICH garment/dog the phrase means? (Step 2 is swap.py: every caption with its own maps.) CPU after maps.py.
    python which.py [B|validation]   -> which_{split}.json"""
import pickle, sys
from count import *
from sklearn.metrics import roc_auc_score
from lcr import cache, look
NAMES = sorted(set(COL.values())); NOUNS = sorted(KIND)


def queries():
    """OWLv2 text embeddings of 'noun' and 'colour noun' (word-ensemble of three templates)"""
    f = HERE / "tmp/queries.npz"
    if f.exists(): z = np.load(f); return dict(zip(map(str, z["k"]), z["v"]))
    import torch; from transformers import Owlv2ForObjectDetection, Owlv2Processor
    P = Owlv2Processor.from_pretrained(config.OWL_NAME, local_files_only=True); M = Owlv2ForObjectDetection.from_pretrained(config.OWL_NAME, local_files_only=True).eval(); K = NOUNS + [f"{c} {n}" for c in NAMES for n in NOUNS]; E = 0
    for t in ("a photo of a {}", "{}", "a close-up photo of a {}"):
        v = []
        for s in range(0, len(K), 64):
            e = P(text=[t.format(k) for k in K[s:s + 64]], return_tensors="pt", padding="max_length")
            with torch.no_grad(): q = M.owlv2.text_projection(M.owlv2.text_model(input_ids=e["input_ids"], attention_mask=e["attention_mask"]).pooler_output)
            v.append((q / q.norm(dim=-1, keepdim=True)).numpy())
        E = E + np.concatenate(v)
    E = E / np.linalg.norm(E, axis=1, keepdims=True); np.savez(f, k=np.array(K), v=E.astype(np.float32)); return dict(zip(K, E.astype(np.float32)))


class Scene:
    """OWLv2 proposals of one picture and the logits of any word at each of them"""
    def __init__(s, P, Q): s.b = P["boxes"].astype(np.float32); e = P["embeds"].astype(np.float32); s.e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9); s.obj = P["objectness"].astype(np.float32); s.sh = P["shift"].astype(np.float32); s.sc = P["scale"].astype(np.float32); s.Q = Q; s.ok = look.size_ok(s.b, 0) & (look.box_area(s.b) > 0)
    def logit(s, word): return np.where(s.ok, (s.e @ s.Q[word] + s.sh) * s.sc, -1e9)
    def look(s, att, a=.5, g=.5): return int(np.where(s.ok, look.region_score(att, s.b, s.obj, alpha=a, gamma=g), -1e9).argmax())
    def colours(s, i, noun):
        v = np.array([s.e[i] @ s.Q[f"{c} {noun}"] for c in NAMES]); return v * s.sc[i]
    def true(s, i, noun, said):
        """log-odds of the said colour against the best other colour at proposal i"""
        v = s.colours(i, noun); m = np.isin(NAMES, said); return float(v[m].min() - v[~m].max())


def places(S, amap, noun, said, rng):
    n = S.logit(noun); p = np.max([S.logit(f"{c} {noun}") for c in said], 0); d = int(n.argmax()); near = np.flatnonzero(n >= n[d] - 1.5); out = dict(detector=d, detector_phrase=int(p.argmax()), largest=int(near[look.box_area(S.b[near]).argmax()]))
    for k, a in amap.items(): out[k] = S.look(a)
    # attention x detector: Look only decides between the boxes the detector accepts as this noun
    for k, a in amap.items():
        r = look.region_score(a, S.b, S.obj); q = np.where(S.ok, np.log(np.clip(r, 1e-6, None)) + np.log(1 / (1 + np.exp(-np.clip(n, -30, 30))) + 1e-6), -1e9); out[k + "+det"] = int(q.argmax())
    far = [j for j in np.flatnonzero(n >= n[d] - 3) if look.iou(S.b[out["look_noun"]], S.b[[j]])[0] < .3]; out["other"] = int(rng.choice(far)) if len(far) else d; return out


def norm(a): a = a.astype(np.float32).reshape(24, 24); return a / a.sum() if a.sum() > 0 else np.full((24, 24), 1 / 576, np.float32)


def boot(f, ids, n=1000):
    ids = np.array(ids); u = np.unique(ids); pos = {i: np.flatnonzero(ids == i) for i in u}; rng = np.random.default_rng(415); v = []
    for _ in range(n):
        try: v.append(f(np.concatenate([pos[i] for i in rng.choice(u, len(u))])))
        except ValueError: pass
    return [round(float(x), 3) for x in (f(np.arange(len(ids))), *np.quantile(v, [.025, .975]))]


def main(split):
    Q = queries(); owl = cache.OwlCache("train" if split == "B" else split); M = pickle.load(open(HERE / f"tmp/maps_human_{split}.pkl", "rb")); rng = np.random.default_rng(415); J = []; skip = collections.Counter()
    for iid in data.ids(split):
        ch, people, sent = human(iid); S = None
        for l in sent.splitlines():
            for m in grounding._PHRASE.finditer(l):
                c, ph = m.group(1), m.group(3); hit = coloured(ph)
                if c not in ch or not hit: continue
                raw = grounding._PHRASE.sub(lambda x: x.group(3), l).strip().lower(); mp = M.get((iid, raw)); before = claims.words(grounding._PHRASE.sub(lambda x: x.group(3), l[:m.start()]).lower()); ci, said, j, noun, kind = hit[-1]; o = len(before)
                if mp is None or mp["words"][:o + j + 1] != claims.words(raw)[:o + j + 1]: skip["words"] += 1; continue
                G = np.array(ch[c]["box"], np.float32); riv = {k: np.array(e["box"], np.float32) for k, e in ch.items() if k != c and e["kind"].most_common(1)[0][0] == kind and max(look.iou(g, np.array(e["box"], np.float32)).max() for g in G) < .3}
                S = S or Scene(owl[data.parse_id(iid)[1]], Q); amap = dict(look_colour=norm(mp["att"][mp["pos"][o + ci] - 1]), look_noun=norm(mp["att"][mp["pos"][o + j] - 1])); pl = places(S, amap, noun, said, rng)
                hits = {k: float(look.iou(S.b[i], G).max()) for k, i in pl.items()}; rh = {k: max([float(look.iou(S.b[i], r).max()) for r in riv.values()], default=0.) for k, i in pl.items()}
                # swapped: a colour that a rival has and G never has
                sw = sorted({x for r in riv for x in ch[r]["col"]} - set(ch[c]["col"]) - set(said)); swap = [sw[rng.integers(len(sw))]] if sw else None; h = int(look.iou(G[0], S.b).argmax()); row = dict(ci=o + ci, j=o + j, id=iid, cap=raw, phrase=ph, said=said, noun=noun, kind=kind, chain=c, G=G.tolist(), rivals=len(riv), people=len(people), swap=swap, place=pl, iou=hits, riou=rh, box={k: S.b[i].tolist() for k, i in pl.items()})
                for tag, col in (("T", said), ("F", swap)):
                    if col is None: continue
                    P2 = pl if tag == "T" else {**pl, "detector_phrase": int(np.max([S.logit(f"{x} {noun}") for x in col], 0).argmax())}; row["s" + tag] = {**{k: S.true(i, noun, col) for k, i in P2.items()}, "human_box": S.true(h, noun, col), "whole": float(np.min([S.logit(f"{x} {noun}").max() for x in col]))}
                J.append(row)
    pickle.dump(J, open(HERE / f"tmp/which_{split}.pkl", "wb")); R = dict(phrases=len(J), skipped=dict(skip)); print(R)
    for name, f in dict(one=lambda j: j["rivals"] == 0, several=lambda j: j["rivals"] > 0, several_wear=lambda j: j["rivals"] > 0 and j["kind"] != "dog", several_dog=lambda j: j["rivals"] > 0 and j["kind"] == "dog", small=lambda j: j["rivals"] > 0 and j["kind"] != "dog" and j["iou"]["largest"] < .5).items():
        X = [j for j in J if f(j)]
        if len(X) < 10: continue
        ids = [j["id"] for j in X]; H = {k: np.array([j["iou"][k] >= .5 for j in X], float) for k in X[0]["place"]}; W = {k: np.array([j["riou"][k] >= .5 and j["iou"][k] < .5 for j in X], float) for k in H}
        R[name] = dict(n=len(X), images=len(set(ids)), hit={k: round(v.mean(), 3) for k, v in H.items()}, on_a_rival={k: round(v.mean(), 3) for k, v in W.items()}, gap={f"{a} - {b}": boot(lambda s, a=a, b=b: (H[a][s] - H[b][s]).mean(), ids) for a in ("look_noun", "look_noun+det") for b in ("detector", "detector_phrase", "largest")})
    json.dump(R, open(HERE / f"which_{split}.json", "w"), indent=1); print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "B")
