"""Score the blind three-way audit. Wrong objects per caption, written before the key was opened (Claude, not human). B = broken sentence."""
from ceilings import *
L = """0:000 1:11 2:010 3:10 4:10 5:000 6:011 7:100 8:000 9:011 10:10 11:110B 12:000B 13:000 14:0B11 15:000 16:10 17:000 18:100 19:00B0 20:000 21:000
22:00 23:00 24:000 25:000B 26:000 27:000 28:010 29:101 30:000 31:000 32:000 33:110 34:10 35:000 36:101 37:101 38:000 39:0B00 40:001 41:000 42:000 43:110
44:00 45:011 46:000B 47:111B 48:21B1"""
key = json.load(open(H / "ab_key.json")); lab = {}
for t in L.split():
    n, s = t.split(":"); v = []
    for ch in s:
        if ch == "B": v[-1] = (v[-1][0], 1)
        else: v.append((int(ch), 0))
    assert len(v) == len(key[int(n)]["shown"]), (n, v, key[int(n)]["shown"]); lab[int(n)] = v
G = J("retell_eval_B_cal_LCR-G.json")["captions"]; ga = J("retell_eval_B_cal_LCR-A.json")["captions"]
def val(n, which): return lab[n][key[n][which]]
def final(n, sysn):
    k = key[n]; bad = [f for f in F[k["id"]] if s4(f)]
    stuff = all(f["kind"] == "stuff" for f in bad); distrust = any(dis(f) for f in bad)
    acc = tok(G[k["id"]]) == k["shown"][k["regen"]]
    return {"draft": "draft", "regen, no re-check": "regen", "LCR-G": "regen" if acc else "draft", "rule edit": "edit",
            "LCR-G, stuff exempt": "regen" if acc and not stuff else "draft", "rule edit, stuff exempt": "edit" if not stuff else "draft",
            "rule edit, only P<.5": "edit" if distrust else "draft", "regen, only P<.5": "regen" if distrust and acc else "draft",
            "regen else edit, stuff exempt": "draft" if stuff else "regen" if acc else "edit"}[sysn]
print(len(key), "images; claims per image over them", np.mean([len(claims.extract(row[k['id']]['draft'])) for k in key]))
for s in ("draft", "regen, no re-check", "LCR-G", "LCR-G, stuff exempt", "regen, only P<.5", "rule edit", "rule edit, stuff exempt", "rule edit, only P<.5", "regen else edit, stuff exempt"):
    v = [val(n, final(n, s)) for n in range(len(key))]; d = [val(n, "draft") for n in range(len(key))]
    print(f"{s:32s} wrong objects {sum(x[0] for x in v):2d} | images better {sum(x[0]<y[0] for x,y in zip(v,d))} worse {sum(x[0]>y[0] for x,y in zip(v,d))} | broken {sum(x[1] for x in v)} | changed {sum(final(n,s)!='draft' for n in range(len(key)))} | non-person claims {sum(sum(c.kind!='person' for c in claims.extract(key[n]['shown'][key[n][final(n,s)]])) for n in range(len(key)))}")
for name, f_ in (("only stuff", lambda b: all(f["kind"] == "stuff" for f in b)), ("has replace", lambda b: any(f["act"] == "replace" for f in b)), ("remove, not only stuff", lambda b: not any(f["act"] == "replace" for f in b) and any(f["kind"] != "stuff" for f in b))):
    N = [n for n in range(len(key)) if f_([f for f in F[key[n]["id"]] if s4(f)])]
    print(f"  {name:24s} n {len(N)}: draft {sum(val(n,'draft')[0] for n in N)}, regen {sum(val(n,'regen')[0] for n in N)}, edit {sum(val(n,'edit')[0] for n in N)} wrong; edit broken {sum(val(n,'edit')[1] for n in N)}")
if "-v" in sys.argv:
    for n, k in enumerate(key):
        b = [f for f in F[k["id"]] if s4(f)]; acc = tok(G[k["id"]]) == k["shown"][k["regen"]]
        print(n, [(f["cls"], f["act"], f["sub"], "P=%.2f" % f["p"] if f["p"] is not None else None, "refs%d" % f["n"], "det%.1f" % f["det"], "vqa%.2f" % (f["vqa"] or -1)) for f in b], "| D", val(n, "draft")[0], "R", val(n, "regen")[0], "E", val(n, "edit")[0], "acc" if acc else "rej", "|", k["shown"][k["draft"]], "=>", k["shown"][k["regen"]])
