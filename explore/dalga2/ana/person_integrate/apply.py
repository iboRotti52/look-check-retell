"""Puts the person question into the system, ONLY after both of its rounds have passed. From the project folder: .venv/bin/python explore/dalga2/ana/person_integrate/apply.py"""


def sub(p, *P):
    s = open(p).read()
    for a, b in P:
        assert s.count(a) == 1, (p, a[:70], s.count(a)); s = s.replace(a, b)
    return p, s


W = [sub("explore/learned/lcr_rows.py",
         ("goes on (verb_system.py) -> the same thing", "goes on (verb_system.py) -> it doubts the word of a person in a caption without a doubted word or object -> the better word (person_word.py) -> the same thing"),
         ('"rand" the chain with a random object doubted instead.', '"rand" the chain with a random object doubted instead. Every row gets the person step; "no_person" is the system without it.'),
         ("import one_repair\n", "import one_repair\nimport person_word\n"), ("import eye_system as Y\n", "import eye_system as Y\nimport verb_system as VS\n"),
         ("; return {a: {i: once(t) for i, t in c.items()} for a, c in A.items()}", "; eye, K = VS.Eye(stem.split(\"-\")[0]), one_repair.doubts(stem)[0]\n    A = {a: person_word.repair(c, eye, K) for a, c in A.items()} | dict(no_person=A[\"system\"]); return {a: {i: once(t) for i, t in c.items()} for a, c in A.items()}")),
     sub("explore/learned/exam.py", ('"one_repair", "own_data", ', '"one_repair", "person_word", "own_data", '), ("if Check believes the result (verb_system.py) -> a phrase", "if Check believes the result (verb_system.py) -> in a caption without a doubted word or object that names one person: man, woman, boy or girl with less than 0.2 of what people write among these four, while another has at least 0.5, gives way to that word, pronouns included (person_word.py) -> a phrase")),
     sub("explore/learned/test_lcr_rows.py", ('monkeypatch.setattr(M.one_repair, "rows",', 'monkeypatch.setattr(M.VS, "Eye", lambda s: None); monkeypatch.setattr(M.person_word, "doubt", lambda eye, i, t: ("cat", "dog") if "cat" in t else None); monkeypatch.setitem(M.person_word.FORMS, "cat", "boy"); monkeypatch.setitem(M.person_word.FORMS, "dog", "boy"); monkeypatch.setattr(M.one_repair, "rows",'),
         ('assert set(r) == {"system", "chain", "words", "rand"} and r["system"] == dict(a="a cup", b="a man walks in the rain", c="a cat sits.")', 'assert set(r) == {"system", "chain", "words", "rand", "no_person"} and r["system"] == dict(a="a cup", b="a man walks in the rain", c="a dog sits") and r["no_person"]["c"] == "a cat sits."'),
         ('c="a cat sits.") and r["words"]', 'c="a dog sits") and r["words"]'))]
for p, s in W:
    open(p, "w").write(s)
print("done")
