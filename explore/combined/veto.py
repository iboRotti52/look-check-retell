"""If the closer look says the doubted word again, leave the draft (protocol, "Veto"). CPU -> veto.json"""
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import compare as C  # noqa: E402
import graded as D  # noqa: E402
import ladder as L  # noqa: E402
from lcr import cache, chair, coco, config  # noqa: E402


def main():
    coco.register(); ev = runpy.run_path(str(config.ROOT / "scripts" / "55_coco_chair.py"), run_name="coco_chair"); metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt")
    K, J = (cache.load_json(config.ROOT / "output" / "judge" / "primary" / f) for f in ("key.json", "labels.json")); judged = {(k["split"], k["id"]): {m: J[str(n)][a] for a, m in k["letters"].items()} for n, k in enumerate(K, 1)}
    R, U, votes = {}, {"primary": [], "veto": []}, {"primary": [], "veto": []}
    for split in ("fit", "dev", "git"):
        T, p, ids, texts, drafts = D.load(split, ev, metric, raw=True); man = {i: coco.row(i) for i in drafts}; todo = C.worst(T, p); cap = {n: dict(drafts) for n in U}; n_veto = [0, 0]
        for i, j in todo.items():
            c, t = T[j]["cls"], texts[i, T[j]["cls"]]; cap["primary"][i] = C.cascade(drafts[i], c, t, L.STEPS["untrained"]); cap["veto"][i] = C.veto(drafts[i], c, t)
            same = C.words(cap["veto"][i]) == C.words(cap["primary"][i]); n_veto[int(T[j]["right"])] += not same
            if (split, i) in judged:
                f = judged[split, i]; votes["primary"].append([f["primary"]["absent"], np.sign(f["draft"]["rank"] - f["primary"]["rank"])]); g = f["primary"] if same else f["draft"]
                votes["veto"].append([g["absent"], np.sign(f["draft"]["rank"] - g["rank"])])
        R[split] = dict(vetoed_wrong=n_veto[0], vetoed_right=n_veto[1])
        for n in U:
            m = ev["score_captions"](cap[n], drafts, man, metric); s = m.sum(0); u = C.utility(m); U[n].append(u); W = np.random.default_rng(415).multinomial(len(u), np.full(len(u), 1 / len(u)), 2000) / len(u)
            R[split][n] = dict(U=float(u.mean()), ci95=np.quantile(W @ u, [.025, .975]).round(2).tolist(), removed=[int(s[7]), int(s[8])], added=[int(s[9]), int(s[10])], CHAIR_i=float(100 * s[2] / s[1]))
        print(split, *R[split].items(), sep="\n  ")
    for n in U:
        v = np.array(votes[n], float); R[n] = dict(U=float(np.concatenate(U[n]).mean()), absent=int(v[:, 0].sum()), better=int((v[:, 1] > 0).sum()), worse=int((v[:, 1] < 0).sum())); print(n, R[n])
    a, b = R["veto"], R["primary"]; R["adopted"] = a["U"] >= b["U"] - 1e-9 and a["better"] - a["worse"] >= b["better"] - b["worse"]; print("adopted:", R["adopted"]); cache.save_json(R, HERE / "veto.json")


if __name__ == "__main__":
    main()
