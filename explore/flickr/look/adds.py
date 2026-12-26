"""Does Look add anything to the two rivals without a place? Logistic fit on B, tested on validation. -> adds.json"""
from swap import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
D = {s: pickle.load(open(HERE / f"tmp/rivals_{s}.pkl", "rb")) for s in ("B", "validation")}; R = {}
for name, f in dict(swap=lambda x: "draft" not in x, drafts=lambda x: "draft" in x and x["y"] is not None).items():
    A, V = ([x for x in D[s] if f(x)] for s in ("B", "validation")); y = np.array([x["y"] for x in V]); ids = [x["id"] for x in V]; o = {}
    for k, c in dict(no_place=["captioner", "itm"], with_look=["captioner", "itm", "look_colour", "look_bare"]).items():
        X = lambda K: np.array([[x["s"][q] for q in c] for x in K]); o[k] = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced")).fit(X(A), [x["y"] for x in A]).decision_function(X(V))
    R[name] = dict(n=len(y), wrong=int((1 - y).sum()), auc={k: boot(lambda i, k=k: auc(y[i], o[k][i]), ids) for k in o}, gain=boot(lambda i: auc(y[i], o["with_look"][i]) - auc(y[i], o["no_place"][i]), ids))
json.dump(R, open(HERE / "adds.json", "w"), indent=1); print(R)
