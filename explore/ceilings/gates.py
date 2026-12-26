"""Which gate is worth acting on, judged by the audit labels (Claude, not human), stratum-weighted to all 4,530 claims of B.
In-sample sweep on 144 decided claims, so differences between neighbouring rows mean nothing."""
from common import *
K = json.load(open(H / "audit_key.json")); L = json.load(open(H / "audit_labels.json"))
for k, l in zip(K, L): k["y"] = l["label"]
def run(unclear):
    A = [k for k in K if k["y"] != "U" or unclear]
    n = {s: sum(k["stratum"] == s for k in A) for s in {k["stratum"] for k in A}}
    w = lambda k: k["N"] / n[k["stratum"]]; wr = lambda k: k["y"] == "W" or (k["y"] == "U" and unclear == "wrong")
    T = sum(w(k) for k in A if wr(k)); N = sum(w(k) for k in A); print(f"unclear={unclear or 'dropped'}: true wrong ~{T:.0f}/{N:.0f} = {100*T/N:.1f}%")
    acted = lambda k: k["act"] in ("replace", "remove"); v = lambda k: 1. if k["vqa"] is None else k["vqa"]
    p = lambda k: 1. if k["p"] is None else k["p"]
    G = {"S4": acted, "S4 & P<.5 (LCR-A)": lambda k: acted(k) and p(k) < .5, "P<.5 (LCR-A+)": lambda k: p(k) < .5, "P<.4": lambda k: p(k) < .4, "P<.3": lambda k: p(k) < .3,
         "S4 & VQA<.5": lambda k: acted(k) and v(k) < .5, "S4 & VQA<.9": lambda k: acted(k) and v(k) < .9, "S4 things only": lambda k: acted(k) and k["kind"] == "thing", "S4 non-stuff": lambda k: acted(k) and k["kind"] != "stuff", "P<.5 & VQA<.9": lambda k: p(k) < .5 and v(k) < .9,
         "P<.5 & VQA<.5": lambda k: p(k) < .5 and v(k) < .5, "P<.5 & (S4 or VQA<.5)": lambda k: p(k) < .5 and (acted(k) or v(k) < .5)}
    for g, f in G.items():
        a = [k for k in A if f(k)]; hit = sum(w(k) for k in a if wr(k)); tot = sum(w(k) for k in a)
        print(f"  {g:26s} raw {sum(map(wr,a))}/{len(a)}  acts {tot:4.0f} precision {hit/max(tot,1):.2f} recall {hit/T:.2f} net {2*hit-tot:+.0f} claims ({100*(2*hit-tot)/N:+.1f} pt)")
for u in (None, "wrong", "correct"): run(u)
print("wrong by class:", sorted(k["cls"] for k in K if k["y"] == "W"))
print("wrong not acted by S4, detector margin:", [(k["cls"], round(k["det"], 1), None if k["vqa"] is None else round(k["vqa"], 2), round(k["p"] or 1, 2)) for k in K if k["y"] == "W" and k["act"] not in ("replace", "remove")])
