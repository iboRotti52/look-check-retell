"""Every project module that the final run imports must be in the frozen list: a file outside it could change unnoticed or be missing on a new machine."""
import ast
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; sys.path[:0] = [str(HERE)]
FOLDERS = [ROOT / f"explore/{d}" for d in ("learned", "roots/eylem_sayi", "combined", "zoom", "cem", "evidence", "second_look", "external")]
RUN = [f"explore/learned/{f}.py" for f in ("exam", "eye_system", "verb_system", "one_repair", "lcr_rows", "once", "eye_law", "tagger", "exam_judge", "judge_distinct")] + ["explore/roots/eylem_sayi/rivaleye.py", "explore/external/drafts.py"]


def imported(path):
    """Modules named by the import statements of a file, also inside functions."""
    for n in ast.walk(ast.parse(path.read_text())):
        if isinstance(n, ast.Import):
            yield from (a.name.split(".")[0] for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
            yield n.module.split(".")[0]


def closure(files):
    todo, seen = [ROOT / f for f in files], set()
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f); top = {n.names[0].name.split(".")[0] if isinstance(n, ast.Import) else (n.module or "").split(".")[0] for n in ast.parse(f.read_text()).body if isinstance(n, (ast.Import, ast.ImportFrom))}
        names = set(imported(f)) if str(f.relative_to(ROOT)) in files else top                      # what a helper imports only inside its own functions is not needed to load it
        todo += [d / f"{m}.py" for m in names for d in FOLDERS if (d / f"{m}.py").exists()]
    return {str(f.relative_to(ROOT)) for f in seen}


def test_the_frozen_list_covers_the_final_run():
    sys.path[:0] = [str(ROOT / "explore/learned")]
    import exam
    missing = sorted(closure(RUN) - set(exam.frozen_files())); assert not missing, missing
