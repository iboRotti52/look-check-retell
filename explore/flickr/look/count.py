"""Step 0: coloured nouns in the drafts and in the human captions, with human boxes. CPU -> tmp/items.pkl, count.json"""
import collections, json, pickle, re, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(ROOT)]; HERE = Path(__file__).parent
from lcr import claims, config, data, grounding
from lcr.look import iou, box_area
COL = dict(red="red", orange="orange", yellow="yellow", green="green", blue="blue", purple="purple", pink="pink", brown="brown", tan="brown", beige="brown", black="black", white="white", gray="gray", grey="gray", silver="gray", gold="yellow", golden="yellow", maroon="red", navy="blue")
FILL = set("and striped small large big little long short sleeved plaid sleeve sleeveless old checkered colored bright light dark t tank polo baseball football soccer tee button hooded winter ski life wet bathing swim sweat patterned dress".split())
WEAR = {w: k for k, ws in dict(top="shirt tshirt jersey jacket coat sweater sweatshirt hoodie vest top shirts jackets jerseys coats sweaters blouse", dress="dress suit uniform costume uniforms dresses outfit costumes robe", bottom="shorts pants jeans trousers skirt trunks", head="hat cap helmet helmets hats caps", swim="bikini swimsuit wetsuit").items() for w in ws.split()}
ANIMAL = {w: "dog" for w in "dog dogs puppy puppies".split()}
KIND = {**WEAR, **ANIMAL}; kindof = lambda k: "dog" if k == "dog" else "wear"


def coloured(text):
    """[(colour index in words, colours, noun index, noun, kind)]"""
    ws, out = claims.words(text), []
    for j, w in enumerate(ws):
        if w not in KIND: continue
        k, s = j - 1, []
        while k >= 0 and j - k <= 5 and (ws[k] in COL or ws[k] in FILL):
            if ws[k] in COL: s.append(k)
            k -= 1
        # head noun only: "black dress shirt", "dog collar"
        if s and not (j + 1 < len(ws) and ws[j + 1] in KIND): out.append((min(s), sorted({COL[ws[x]] for x in s}), j, w, KIND[w]))
    return out


def human(iid):
    """every coloured/uncoloured garment or dog chain: dict chain -> boxes, colours(Counter), kinds; and person boxes; and phrases per sentence"""
    pid = grounding.photo_id(iid); R = grounding.ROOT; sent = (R / "Sentences" / f"{pid}.txt").read_text(); _, B = grounding.parse_boxes((R / "Annotations" / f"{pid}.xml").read_text())
    ch, people = {}, []
    for c, types, ph in grounding.parse_sentences(sent):
        if c not in B: continue
        if "people" in types: people += B[c]; continue
        ws = claims.words(ph); hit = [w for w in ws if w in KIND]
        if not hit: continue
        e = ch.setdefault(c, dict(box=B[c], col=collections.Counter(), kind=collections.Counter())); e["kind"][KIND[hit[-1]]] += 1
        for _, s, _, _, _ in coloured(ph): e["col"].update(s)
    people = np.unique(np.round(np.array(people, np.float32).reshape(-1, 4), 3), axis=0)
    return ch, people, sent


if __name__ == "__main__":
    out, R = {}, {}
    for split, stem in (("B", "A_B_lcr4"), ("validation", "A_validation_lcr4")):
        rows = json.load(open(config.CACHE / f"pipeline/{stem}.json")); D = []; n_any = 0; n_col = 0
        for r in rows:
            ch, people, _ = human(r["id"]); refs = [coloured(c) for c in data.references(r["id"])]; C = coloured(r["draft"]); n_any += bool(set(claims.words(r["draft"])) & set(KIND)); n_col += bool(set(claims.words(r["draft"])) & set(COL))
            for ci, s, j, w, k in C:
                same = [x[1] for ref in refs for x in ref if x[4] == k]; hc = collections.Counter(c for x in same for c in x)
                boxed = {c: e for c, e in ch.items() if e["kind"].most_common(1)[0][0] == k}
                D.append(dict(id=r["id"], draft=r["draft"], ci=ci, said=s, j=j, noun=w, kind=k, votes=len(same), human=dict(hc), wrong=(not set(s) & set(hc)) if same else None, partial=(bool(set(s) - set(hc))) if same else None, chains=len(boxed), people=len(people), anywhere=any(set(s) & set(e["col"]) for e in ch.values())))
        out[split] = D; Y = [d for d in D if d["wrong"] is not None]; W = [d for d in Y if d["wrong"]]
        f = lambda L, g: {k: sum(kindof(d["kind"]) == k and g(d) for d in L) for k in ("wear", "dog")}
        R[split] = dict(drafts=len(rows), name_a_garment_or_dog=n_any, any_colour_word=n_col, drafts_coloured=len({d["id"] for d in D}), coloured=f(D, lambda d: 1), with_human_colour=f(Y, lambda d: 1), wrong=f(W, lambda d: 1), wrong_2votes=f(W, lambda d: d["votes"] >= 2), several_people=f(Y, lambda d: d["people"] >= 2), several_people_wrong=f(W, lambda d: d["people"] >= 2), wrong_but_colour_on_other_boxed_thing=f(W, lambda d: d["anywhere"]))
        print(split, json.dumps(R[split], indent=1))
    pickle.dump(out, open(HERE / "tmp/items.pkl", "wb")); json.dump(R, open(HERE / "count.json", "w"), indent=1)
    [print(d["draft"], d["said"], d["noun"], d["human"], d["people"]) for d in out["B"] if d["wrong"]][:0]
    W = [d for d in out["B"] if d["wrong"]]; [print(d["id"], "|", d["draft"], "|", d["said"], d["noun"], "| human", d["human"], "people", d["people"]) for d in W[:40]]
