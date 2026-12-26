"""One repair per doubted draft, chosen by the picture; nothing unbelieved, nothing changed without a doubt."""
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import one_repair as M  # noqa: E402

IDF = dict(dog=2., sheep=3., man=1., walking=2.); USE = dict(dog=0., sheep=.8, man=.9, walking=.5); POOL = {"a man walking a dog": -.5, "a man walking sheep": -.6, "a sheep": -.1}


def test_fit_and_choice():
    assert M.fit("a man walking sheep", USE, IDF) > M.fit("a man walking a dog", USE, IDF) > 0 == M.fit("a the", USE, IDF); assert M.fit("a man zorb", USE, IDF) < M.fit("a man", USE, IDF)
    long = lambda t: len(t.split()) > 2; assert M.choose(POOL, long, USE, IDF) == "a man walking sheep"; assert M.choose(POOL, long, USE | dict(dog=.9, sheep=0.), IDF) == "a man walking a dog"; assert M.choose(POOL, long, None, IDF) == "a man walking a dog"; assert M.choose(POOL, lambda t: False, USE, IDF) is None


def test_rows(tmp_path, monkeypatch):
    save = lambda n, x: (tmp_path / n).write_text(json.dumps(x)); monkeypatch.setattr(M.Y, "OUT", tmp_path); monkeypatch.setattr(M.Y, "P", tmp_path)
    save("A_x_lcr4.json", [dict(id=i, draft=t) for i, t in dict(a="A dog on a bed.", b="a man stands here now.", c="a cat sits.", d="a giraf.").items()]); e = dict(re_look="a sheep on a bed", re_else="", cut="")
    save("sys_x.json", dict(spelt=dict(d="a giraffe"), doubted=dict(a=dict(word="dog", edits=e, lp={"a sheep on a bed": -.1}, pool={"a wolf on a bed": -.2, "a dog on a bed": 0.})))); save("own_x.json", dict(d={"a dog and a giraffe": -.1}))

    class Belief:
        def __init__(self, images): pass
        def use(self, i): return {}
        def ok(self, i, draft, objects=True): return lambda t: t != M.C.words(draft) and (not objects or "dog" not in t)
    monkeypatch.setattr(M, "Belief", Belief); r = M.rows("x"); keep = dict(c="a cat sits.")
    assert r["system"] == dict(a="a sheep on a bed", b="a man stands here now.", d="a giraf.", **keep); assert r["no_look"]["a"] == r["elsewhere"]["a"] == r["pool"]["a"] == "a wolf on a bed"      # no believed caption: the draft stays (d)
    assert r["no_object"] == dict(a="A dog on a bed.", b="a man stands here now.", d="a dog and a giraffe", **keep)
