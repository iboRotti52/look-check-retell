"""Second review: recompute dev / GIT / break-even / race / interventions with an own CHAIR matcher and own bootstrap. COCO dev and cocofit only."""
import json, re, sys, glob, collections
import numpy as np
P = "data/cache/pipeline/"; J = lambda f: json.load(open(f))
node = {}
for l in open("data/coco/chair_synonyms.txt"):
    f = [s.strip().lower() for s in l.split(",") if s.strip()]
    for s in f: node[s] = f[0]
SPECIAL = {f"{a} {b}": b for a in ("baby", "adult") for b in "bird cat dog horse sheep cow elephant bear zebra giraffe".split()} | {"passenger jet": "jet", "passenger train": "train", "bow tie": "tie", "toilet seat": "toilet", "home plate": None, "train track": None, "baby animal": None, "adult animal": None}
IRR = dict(children="child", men="man", women="woman", people="people", geese="goose", mice="mouse", knives="knife", policemen="policeman", snowmen="snowman")
VOC = {w for s in [*node, *SPECIAL] for w in s.split()}
def sing(w):
    if w in VOC: return w
    for c in (IRR.get(w), w[:-3] + "man" if w.endswith("men") else None, w[:-3] + "y" if w.endswith("ies") else None, w[:-3] + "f" if w.endswith("ves") else None, w[:-3] + "fe" if w.endswith("ves") else None, w[:-1] if w.endswith("s") else None, w[:-2] if w.endswith("es") else None):
        if c and c in VOC: return c
    return w
def ment(t):
    w = [sing(x) for x in re.findall(r"[a-z]+", t.lower())]; out = []; i = 0
    while i < len(w):
        for n in (3, 2, 1):
            s = " ".join(w[i:i + n])
            if len(w) - i >= n and n > 1 and s in SPECIAL:
                s = SPECIAL[s]; out += [node[s]] if s in node else []; i += n; break
            if len(w) - i >= n and s in node and (n > 1 or True): out.append(node[s]); i += n; break
        else: i += 1
    return out
def manifest(part): return {("cocodev" if part == "dev" else "cocofit") + f"{k // 1000}_{k % 1000:04d}": r for k, r in enumerate(J(f"data/coco/karpathy_{part}.json")["images"])}
DEV, FIT = manifest("dev"), manifest("fit")
TR = {i: {node[o] for o in r["objects"]} | {m for c in r["captions"] for m in ment(c)} for i, r in {**DEV, **FIT}.items()}
def stat(new, old, ignore=(), keep=None):
    ids = [i for i in old if keep is None or keep(i)]; A = np.zeros((len(ids), 9))
    for n, i in enumerate(ids):
        a, b = [x for x in ment(old[i]) if x not in ignore], [x for x in ment(new[i]) if x not in ignore]; t = TR[i]; g, c = set(a) - set(b), set(b) - set(a)
        A[n] = [len(g - t), len(g & t), len(c - t), len(c & t), len(b), sum(x not in t for x in b), len(a), sum(x not in t for x in a), new[i] != old[i]]
    return A
def show(name, A, seed=1):
    N = len(A); W = np.random.default_rng(seed).multinomial(N, np.ones(N) / N, size=3000); u = 100 * (A[:, 0] - A[:, 1] - A[:, 2] + A[:, 3]); s = A.sum(0)
    c = lambda w: 100 * (w @ A[:, 5]) / (w @ A[:, 4]) - 100 * (w @ A[:, 7]) / (w @ A[:, 6]); q = lambda x: np.quantile(x, [.025, .975]).round(2).tolist()
    print(f"{name:26s} n {N} changed {int(s[8])} out {int(s[0])}/{int(s[1])} in {int(s[2])}/{int(s[3])} U {u.mean():+.2f} {q(W @ u / N)} CHAIR {100*s[7]/s[6]:.2f}->{100*s[5]/s[4]:.2f} diff {c(np.ones(N)):+.2f} {q(c(W))}"); return u
def load(pat): return {i: t for k in (0, 1) for i, t in J(P + pat.format(k))["captions"].items()}
if __name__ == "__main__":
    print("cocofit/dev shared COCO ids:", len({r["image_id"] for r in DEV.values()} & {r["image_id"] for r in FIT.values()}))
    B = {i: r["draft"] for k in (0, 1) for r in J(P + f"A_cocodev{k}_lcr4.json") for i in [r["id"]]}
    print("== BLIP dev"); L = load("coco_eval_cocodev{}_LCR.json"); S = {n: load("coco_eval_cocodev{}_" + n + ".json") for n in ("LCR@ctrl", "LCR@lp", "LCR@rand")}
    show("LCR", stat(L, B)); [show(n, stat(c, B)) for n, c in S.items()]
    G = J(P + "lcr_external_git_captions.json"); D = G["drafts"]
    print("== GIT"); [show(n, stat(c, D)) for n, c in G.items() if n != "drafts"]
    print("== without dining table"); show("BLIP LCR", stat(L, B, {"dining table"})); show("GIT LCR", stat(G["LCR"], D, {"dining table"})); show("GIT cut", stat(G["LCR@cut"], D, {"dining table"}))
    d = stat(G["LCR"], D, {"dining table"}); e = stat(G["LCR@cut"], D, {"dining table"}); x = 100 * ((d - e)[:, 0] - (d - e)[:, 1] - (d - e)[:, 2] + (d - e)[:, 3]); W = np.random.default_rng(2).multinomial(2000, np.ones(2000) / 2000, size=3000)
    print("GIT LCR - cut without table", x.mean().round(2), np.quantile(W @ x / 2000, [.025, .975]).round(2))
    print("== by LVIS/VG membership");
    for nm, k in (("LVIS val", lambda i: DEV[i]["in_lvis_val"]), ("not LVIS val", lambda i: not DEV[i]["in_lvis_val"]), ("outside VG", lambda i: not DEV[i]["in_vg"]), ("in VG", lambda i: DEV[i]["in_vg"])):
        show("BLIP " + nm, stat(L, B, keep=k)); show("GIT " + nm, stat(G["LCR"], D, keep=k))
    print("== break-even")
    for src in ("beam", "n1", "n2"):
        o = {r["id"]: r["draft"] for k in (0, 1) for r in J(P + f"A_cocodev{k}{'' if src == 'beam' else '-' + src}_lcr4.json")}
        u = [show(f"{src} {a}", stat(load(f"breakeven_cocodev{{}}_{src}_{a}.json"), o)) for a in ("S-s4", "S-lp")]; x = u[0] - u[1]; print("   diff", x.mean().round(2), np.quantile(W @ x / 2000, [.025, .975]).round(2))
    print("== race (cocofit)"); E = J("explore/combined/edits.json"); F = {r["id"]: r["draft"] for k in (0, 1, 2) for r in J(P + f"A_cocofit{k}_lcr4.json")}
    print("doubted", len(E), "wrong", sum(x["wrong"] for x in E)); R = {}
    for n in ("cut", "re_look", "re_ctrl", "cemplus_prefix", "plus_look", "plus_ctrl", "plus_guard", "LCR2"):
        R[n] = show(n, stat({**F, **{x["id"]: x[n] for x in E}}, F))
    W = np.random.default_rng(3).multinomial(3000, np.ones(3000) / 3000, size=3000)
    for a, b in (("plus_look", "cut"), ("plus_look", "plus_ctrl"), ("plus_look", "re_look"), ("re_look", "re_ctrl"), ("plus_look", "cemplus_prefix")): x = R[a] - R[b]; print(a, "-", b, x.mean().round(2), np.quantile(W @ x / 3000, [.025, .975]).round(2))
