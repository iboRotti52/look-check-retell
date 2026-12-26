"""After explore/genel/ilk_ilkeler/integrate/apply.sh, from the project folder: the re-ranking control gets the same choice rule as the system, and the freeze describes the choice."""
from pathlib import Path


def sub(f, *pairs):
    p = Path("explore/learned") / f; s = p.read_text(); assert all(s.count(a) == 1 for a, _ in pairs), (f, "has changed: merge by hand")
    for a, b in pairs:
        s = s.replace(a, b)
    return p, s


W = [sub("choice.py", ('elsewhere=("re_else", "cut"))', 'elsewhere=("re_else", "cut"), pool=())')),
     sub("exam.py", ("the first one whose objects are all believed and whose words are real, else the first that drops the word, else the draft ->", "of the candidates whose objects and verbs are believed and whose words are real, the one with the largest log(fit to the picture by the word eye + .05) + log-probability (choice.py), else the first that drops the word, else the draft ->"))]
T = Path("explore/learned/test_choice.py"); t = T.read_text()
if "test_reranking" not in t:
    t += '''

def test_reranking_chooses_as_the_system_does():
    """Otherwise the difference between the system and re-ranking would hold the choice rule, not Look."""
    assert M.ROWS["pool"] == () and set(M.ROWS) == {"system", "no_look", "elsewhere", "pool"}
'''
for p, s in [*W, (T, t)]:
    p.write_text(s)
print("done")
