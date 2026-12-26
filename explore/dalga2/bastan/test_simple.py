"""rows() gives the captions that simple.json was scored on, and touches doubted drafts only (cocodev0; the Mac's pools stand in for own_<stem>.json)."""
import sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent)]
import simple as X
def test_rows(tmp_path, monkeypatch):
    X.coco.register(); s = "cocodev0-git"; P = X.pools(); D = X.cache.load_json(X.Y.OUT / f"sys_{s}.json"); load = X.cache.load_json
    monkeypatch.setattr(X.cache, "load_json", lambda p: {i: v for i, v in P.items() if i not in D["doubted"]} if Path(p).name == f"own_{s}.json" else load(p))
    r = X.rows(s); K = X.kinds(s); raw = {q["id"]: q["draft"] for q in load(X.Y.P / f"A_{s}_lcr4.json")}; T = load(X.HERE / "tmp/texts.json")
    assert all(r["one_look"][i] == X.S.R.once(raw[i]) for i in raw if i not in K)
    said = {k.split("|")[1]: v for k, v in T.items() if k.startswith("GIT") and k.split("|")[1] in raw}
    assert said and all(X.C.words(r["one_look"][i]) == v["one_look"] for i, v in said.items())
