"""Candidate e: the claimed object IS in the picture (the eye says so), but Look's place is another thing. The eye is blind to it by construction. -> elsewhere.json, list for the sheets

    python explore/roots/look/elsewhere.py
"""
from base import *


def where(t, d):
    """'on' its own human box, 'other' = on a human box of another kind and off its own, 'nothing' = neither. Uses Look's first box; `any3` = one of its three boxes is on."""
    own, oth = [b for k, _, b in d["human"] if k == t["o"]], [(k, s, b) for k, s, b in d["human"] if k != t["o"]]
    if not own or not t["reg"]:
        return None
    R = [g[0] for g in t["reg"]]; hit = np.maximum(iou(R, own), np.minimum(cover(R, own), 1) * (iou(R, own) > .1)).max(1); inside = np.array([[cover([b], [r])[0, 0] for b in own] for r in R]).max(1)      # share of Look's box inside an own box
    on = (iou(R, own).max(1) >= .3) | (inside >= .7) | (hit >= .7); v = iou(R[:1], [b for *_, b in oth])[0] if oth else np.zeros(1); j = int(v.argmax()); return dict(kind="on" if on[0] else "other" if v[j] >= .5 else "nothing", any3=bool(on.any()), other=oth[j][0] if oth else None, sup=oth[j][1] if oth else None, v=float(v[j]))


if __name__ == "__main__":
    T, D, sup = table(); res, L = {}, []
    for src in SRC:
        A = [t for t in T if t["src"] == src]; out = collections.Counter()
        for t in A:
            if not t["right"]:
                out["wrong", "seen" if t["p"] < .5 else "missed"] += 1; continue
            w = where(t, D[src, t["id"]])
            if w is None:
                out["right", "no human box"] += 1; continue
            named = {x["o"] for x in A if x["id"] == t["id"]}; k = w["kind"]
            if k == "other":
                k += (" sibling" if w["sup"] == t["sup"] else " foreign") + (" named" if w["other"] in named else " unnamed")
            out["right", k] += 1; k != "on" and out.update([("right, none of 3 places on it", k)] if not w["any3"] else [])
            if k != "on":
                L.append(dict(id=t["id"], src=src, o=t["o"], word=t["word"], p=t["p"], kind=k, any3=w["any3"], other=w["other"], draft=D[src, t["id"]]["draft"], look=t["reg"][0][0], excess=t["reg"][0][1], eye_other=D[src, t["id"]]["eye"].get(w["other"]), at_claim=t["at3"][t["o"]], at_other=t["at3"].get(w["other"]), size=max((b[2] - b[0]) * (b[3] - b[1]) for q, _, b in D[src, t["id"]]["human"] if q == t["o"])))
        res[src] = {" | ".join(k): n for k, n in sorted(out.items())}; print(src); [print("   ", k, n) for k, n in res[src].items()]
    cache.save_json(dict(counts=res, items=L), Path(__file__).parent / "elsewhere.json")
    for x in L:
        x["kind"].startswith("other sibling") and print(x["src"], x["id"], x["word"], "->", x["other"], x["kind"], "any3" if x["any3"] else "", round(x["at_claim"], 2), round(x["at_other"] or 0, 2), "|", x["draft"])
