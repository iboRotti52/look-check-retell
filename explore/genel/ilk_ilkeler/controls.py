"""Controls of the drop-in (say.py) over all images of a set. CPU.   python controls.py cocofit0 cocofit1 cocofit2"""
import say as Q
from say import *
import eye_law
def main(S):
    coco.register(); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); ev = eye_law.ev(); T = {}; raw = {}
    for s in S:
        raw |= {r["id"]: r["draft"] for r in cache.load_json(Y.P / f"A_{s}_lcr4.json")}
        for a, c in rows(s).items():
            if a in ("system", "onepool", "pool", "say", "say_no_look", "say_elsewhere", "say_no_eye"): T.setdefault(a, {}).update(c)
    man = {i: coco.row(i) for i in raw}; m = {a: ev(c, raw, man, metric) for a, c in T.items()}; b = np.random.default_rng(415).integers(0, len(raw), (2000, len(raw))); ci = lambda d: [round(float(d.mean()), 4), *np.quantile(d[b].mean(1), [.025, .975]).round(4).tolist()]; out = {}
    for a, x in m.items():
        out[a] = dict(CIDEr=round(float(x[:, 0].mean()), 4), CIDEr_minus_system=ci(x[:, 0] - m["system"][:, 0]), U=round(float(Y.C.utility(x).mean()), 2), U_minus_system=ci(Y.C.utility(x) - Y.C.utility(m["system"])), CHAIR_i=round(float(100 * x[:, 2].sum() / x[:, 1].sum()), 2)); print(a, out[a])
    d = m["say"][:, 0] - m["say_no_look"][:, 0]; e = m["say"][:, 0] - m["say_elsewhere"][:, 0]; out["say minus no_look / elsewhere, CIDEr"] = [ci(d), ci(e)]; print(ci(d), ci(e)); cache.save_json(out, HERE / f"controls_{S[0]}.json")
main(sys.argv[1:])
