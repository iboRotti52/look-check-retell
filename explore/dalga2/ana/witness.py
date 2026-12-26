"""Does a strong ready-made witness notice what our Check does not? (protocol, "Hazır, güçlü bir tanık")
    python witness.py items          CPU, Mac: final captions -> output/witness/items.json (no labels inside)
    python witness.py ask [limit]    GPU: both questions -> output/witness/answers.json (resumes)
    python witness.py read           CPU, Mac: gate 1
    python witness.py sheets | judged   CPU, Mac: gate 2, on captions that no fault round has shown"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]; sys.path[:0] = [str(ROOT / d) for d in ("explore/learned", "explore/combined", "")]
OUT, MODEL = ROOT / "output/witness", "Qwen/Qwen3-VL-8B-Instruct"
WHOLE = 'Caption: "{t}"\nLook at the picture carefully. Is every detail of this caption correct: the objects, the action, the number of things, the colours, and who is doing what? Answer with one word, Yes or No.'
REPAIR = 'Caption: "{t}"\nIf anything in this caption is wrong for the picture, rewrite it, changing as few words as possible so that it becomes correct. If nothing is wrong, repeat it exactly. Do not add new details. Write only the caption.'
ROUNDS = ("all_rehearse_flickr_beam_faults", "old_random_rehearse_flickr_beam_faults", "final_faults_coco")


def items():
    import exam_judge as J
    from lcr import cache, coco
    coco.register(); J.source(True); D = []
    for s in ("validation", "validation-git"):
        D += [dict(set=s, id=i, text=J.R.Y.C.words(t)) for i, t in sorted(J.R.rows(s)["system"].items())]
    K = json.loads((ROOT / f"output/judge/{ROUNDS[2]}/key.json").read_text())["items"]
    D += [dict(set="coco", id=k["id"], text=J.R.Y.C.words(k["LCR"])) for k in K if k["source"] == "beam"]
    OUT.mkdir(parents=True, exist_ok=True); cache.save_json(D, OUT / "items.json"); print(len(D), {s: sum(d["set"] == s for d in D) for s in ("validation", "validation-git", "coco")}, D[0])


def ask(limit=None):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from lcr import coco, data
    coco.register(); D = json.loads((OUT / "items.json").read_text()); D = D[:: max(len(D) // limit, 1)] if limit else D; f = OUT / "answers.json"; done = json.loads(f.read_text()) if f.exists() else {}
    key = lambda d: f"{d['set']}|{d['id']}"; D = [d for d in D if key(d) not in done]; P = AutoProcessor.from_pretrained(MODEL, padding_side="left"); m = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda").eval(); T = P.tokenizer
    yes, no = ([T.encode(w, add_special_tokens=False)[0] for w in q] for q in (("Yes", "yes"), ("No", "no"))); assert not set(yes) & set(no)

    def batch(q, B, pics):
        M = [[dict(role="user", content=[dict(type="image", image=p), dict(type="text", text=q.format(t=d["text"]))])] for d, p in zip(B, pics)]
        return P.apply_chat_template(M, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", processor_kwargs=dict(padding=True)).to("cuda")
    for s in range(0, len(D), 16):
        B = D[s : s + 16]; pics = [data.load_image(d["id"]).convert("RGB") for d in B]
        with torch.no_grad():
            lp = m(**batch(WHOLE, B, pics), logits_to_keep=1).logits[:, -1].float().log_softmax(-1); x = batch(REPAIR, B, pics); g = m.generate(**x, max_new_tokens=48, do_sample=False)
        for d, l, t in zip(B, lp, T.batch_decode(g[:, x["input_ids"].shape[1] :], skip_special_tokens=True)):
            done[key(d)] = dict(text=d["text"], wrong=float(l[no].logsumexp(0) - l[yes].logsumexp(0)), mass=float(l[yes + no].exp().sum()), repair=t.strip())
        if s // 16 % 20 == 0 or s + 16 >= len(D):
            f.with_suffix(".tmp").write_text(json.dumps(done)); f.with_suffix(".tmp").rename(f); print(len(done), done[key(B[0])], flush=True)


def auroc(s, y):
    import numpy as np
    s, y = np.array(s, float), np.array(y, bool); return float(np.mean(s[y][:, None] > s[~y][None]) + .5 * np.mean(s[y][:, None] == s[~y][None]))


def read():
    import exam_judge as J
    from lcr import cache, coco
    coco.register(); J.source(True); n = J.R.Y.C.words; A = json.loads((OUT / "answers.json").read_text()); F = ("object", "action", "count", "attribute", "broken"); raw = {r["id"]: r["draft"] for r in cache.load_json(J.R.Y.P / "A_validation_lcr4.json")}; R = {}
    for name, rounds, s in (("flickr", ROUNDS[:2], "validation"), ("coco", ROUNDS[2:], "coco")):
        Q = {}
        for t in rounds:
            K, L = json.loads((ROOT / f"output/judge/{t}/key.json").read_text())["items"], json.loads((ROOT / f"output/judge/{t}_view/labels.json").read_text())
            for j, k in enumerate(K):
                a = A.get(f"{s}|{k['id']}")
                for x, text in k["printed"].items():
                    if a and n(text) == n(a["text"]):
                        Q.setdefault(k["id"], (a, {f for f in F if L[str(j + 1)][x][f]}, n(raw[k["id"]]) == n(text) if s == "validation" else n(k["B0"]) == n(text)))
        for part, q in (("untouched", [v for v in Q.values() if v[2]]), ("all", list(Q.values()))):
            y = [bool(v[1]) for v in q]; c = [n(v[0]["repair"]) != n(v[0]["text"]) for v in q]; hit = sum(a and b for a, b in zip(y, c)); r = R[f"{name}/{part}"] = dict(n=len(q), faulty=sum(y), auroc=auroc([v[0]["wrong"] for v in q], y), changed=sum(c), precision=hit / max(sum(c), 1), recall=hit / max(sum(y), 1), kinds={f: [sum(f in v[1] and b for v, b in zip(q, c)), sum(f in v[1] for v in q)] for f in F}); print(name, part, r)
        for v, b in list(zip(Q.values(), (n(v[0]["repair"]) != n(v[0]["text"]) for v in Q.values()))):
            if b:
                print("   ", sorted(v[1]) or "fine", "|", v[0]["text"], "=>", v[0]["repair"][:110])
    g = R["flickr/untouched"]; R["passes"] = bool(g["auroc"] >= .80 or g["precision"] >= .5 and g["recall"] >= .25); print("GATE 1", R["passes"]); cache.save_json(R, HERE / "witness.json")


def sheets(most=160):
    import shutil

    import exam_judge as E
    import judge_distinct as J
    import named
    import numpy as np
    from lcr import cache, coco
    coco.register(); n = E.R.Y.C.words; shown = {(k["id"], n(t)) for r in ROUNDS[:2] for k in json.loads((ROOT / f"output/judge/{r}/key.json").read_text())["items"] for t in k["printed"].values()}
    A = json.loads((OUT / "answers.json").read_text()); T = {k: dict(LCR=n(v["text"]), witness=n(v["repair"])) for k, v in sorted(A.items()) if not k.startswith("coco") and n(v["repair"]) != n(v["text"]) and (k.split("|")[1], n(v["text"])) not in shown}
    pick = sorted(np.random.default_rng(2612).permutation(len(T))[:most]); keys = list(T); print(len(T), "changed and unseen,", len(pick), "judged"); p = OUT / "texts.json"; cache.save_json({keys[i]: T[keys[i]] for i in pick}, p); named.fetch = lambda ids: None
    J.make("witness", str(p), "LCR", "witness"); o = ROOT / "output/judge/witness"; v = o.with_name("witness_view"); shutil.copytree(o / "sheets", v / "sheets"); m = len(cache.load_json(o / "key.json")["items"]); (v / "JUDGE.md").write_text((E.HERE / "JUDGE.md").read_text().rstrip() + "\n\n" + E.RULES + E.SCORE_RULES.replace("LAST", str(m))); print(m, "images", len(list((v / "sheets").iterdir())), "sheets")


def judged():
    import numpy as np
    from lcr import cache
    K, L = cache.load_json(ROOT / "output/judge/witness/key.json")["items"], json.loads((ROOT / "output/judge/witness_view/labels.json").read_text()); assert all(set(L[str(m + 1)]) == set(k["printed"]) for m, k in enumerate(K)); R = {}
    Z = [(k["key"].split("|")[0], k["id"], *(L[str(m + 1)][k["letters"][a]] for a in ("witness", "LCR"))) for m, k in enumerate(K)]
    for name, z in dict(all=Z, ours=[q for q in Z if q[0] == "validation"], git=[q for q in Z if q[0] != "validation"]).items():
        d = np.array([a["score"] - b["score"] for *_, a, b in z], float); _, g = np.unique([q[1] for q in z], return_inverse=True); w = np.random.default_rng(415).multinomial(g.max() + 1, np.full(g.max() + 1, 1 / (g.max() + 1)), 5000)[:, g]; ab = [sum(q[k]["absent"] for q in z) for k in (3, 2)]
        R[name] = r = dict(n=len(d), better=int((d > 0).sum()), worse=int((d < 0).sum()), tie=int((d == 0).sum()), mean=round(float(d.mean()), 2), ci95=np.quantile(w @ d / np.maximum(w.sum(1), 1), [.025, .975]).round(2).tolist(), absent=ab); r["pass"] = bool(r["better"] >= 3 * r["worse"] and r["ci95"][0] > 0 and ab[1] <= ab[0]); print(name, r)
    print("GATE 2", R["all"]["pass"]); cache.save_json(R, HERE / "judged_witness.json")


if __name__ == "__main__":
    a = sys.argv[1:]; dict(items=items, ask=lambda: ask(int(a[1]) if len(a) > 1 else None), read=read, sheets=sheets, judged=judged)[a[0]]()
