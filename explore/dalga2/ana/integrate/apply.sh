#!/usr/bin/env bash
# Makes "one doubt, one repair" the system, ONLY after both judges' conditions hold (protocol, "Tek şüphe, tek onarım"). CPU, about a minute. From the project folder: bash explore/dalga2/ana/integrate/apply.sh
set -euo pipefail
D=explore/dalga2/ana/integrate; L=explore/learned; [[ ! -e results/retell_frozen.json ]] || { echo "already frozen" >&2; exit 1; }
cmp -s $L/lcr_rows.py $D/before/lcr_rows.py && cmp -s $L/exam.py $D/before/exam.py && cmp -s $L/eye_law.py $D/before/eye_law.py && cmp -s colab/run_exam.sh $D/before/run_exam.sh || { echo "a file has changed since this was prepared: merge by hand" >&2; exit 1; }
cp $D/{one_repair.py,say_idf.json,lcr_rows.py,test_one_repair.py,test_lcr_rows.py} $L/
.venv/bin/python - <<'P'
def sub(f, *pairs):
    s = open(f).read()
    for a, b in pairs:
        assert s.count(a) == 1, (f, a[:60], s.count(a)); s = s.replace(a, b)
    open(f, "w").write(s)
i = open("explore/learned/exam.py").read(); a = i.index('recipe="') + 8; b = i.index('"), path); print("frozen"')
open("explore/learned/exam.py", "w").write(i[:a] + "draft (BLIP, half A) -> Check doubts a word that is none, a COCO object it names if P(object in the image) of learned/tagger.py < 0.5, or a verb of a living subject with ?verb < 0.2 while a rival has >= 0.5 (learned/rival) -> Retell, once: for a word or an object, the captioner's 50 own captions and, for an object, its caption continued from the draft with the region enlarged that its attention on that word picks (Look); of those whose objects and verbs are all believed and whose words are real, the one with the largest log(fit to the picture by the word eye + .05) + log-probability, else the draft (one_repair.py); for an action alone, the captioner writes on after the rival verb, if Check believes the result (verb_system.py) -> a phrase said twice in a row (X and X) is said once" + i[b:])
sub("explore/learned/exam.py", ('"lcr_rows", ', '"lcr_rows", "one_repair", '), ("FILES = [", 'FILES = ["explore/learned/say_idf.json", '))
sub("explore/learned/eye_law.py", ('new = {i: v["text"]["system"] for d in D for i, v in d["doubted"].items()}', "new = {i: t for s in S for i, t in one_repair.objects(s).items()}"), ("import compare as C  # noqa: E402\n", "import compare as C  # noqa: E402\nimport one_repair  # noqa: E402\n"))
sub("colab/run_exam.sh", ('each verb python explore/learned/verb_system.py --stems {}\n', 'each verb python explore/learned/verb_system.py --stems {}; each own python explore/learned/one_repair.py --stems {}\n'), ('each lawverb python explore/learned/verb_system.py --stems {}-git\n', 'each lawverb python explore/learned/verb_system.py --stems {}-git; each lawown python explore/learned/one_repair.py --stems {}-git\n'),
    ('run verb_$S python explore/learned/verb_system.py --stems $S $S-git\n', 'run verb_$S python explore/learned/verb_system.py --stems $S $S-git; run own_$S python explore/learned/one_repair.py --stems $S $S-git\n'), ("$O/{sys,verb}_*.json", "$O/{sys,verb,own}_*.json"))
P
bash -n colab/run_exam.sh; export LCR_DEVICE=cpu; .venv/bin/python $L/eye_law.py parameters 2>&1 | grep -v Redirect | tail -1; .venv/bin/python $L/eye_law.py report --split dev 2>&1 | grep -v Redirect | tail -8 | cut -c1-400
.venv/bin/python -m pytest -q $L/test_{one_repair,lcr_rows,once,exam,exam_judge}.py
