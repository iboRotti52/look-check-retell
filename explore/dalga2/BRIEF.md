# Second open wave (six agents, 25 Dec 2026, morning)
CS415 project Look-Check-Retell (LCR): a captioner writes, Look finds the place a word came from, Check looks whether the word is true, Retell tells the caption again. Read first: `docs/SONUC_DIZINI.md` (all numbers and files; the section DÜZELTMELER replaces what stands above it), then the entries of 25 Dec at the end of `docs/RETELL_S4_PROTOKOL.md`. The plain logic Look -> Check -> Retell and image captioning stay the core, and Look stays in the system. The method is frozen on Saturday morning (26 Dec); then the test sets are read once.

**What the first wave settled; do not repeat it without a new argument**
- The system: draft -> real words -> object Check (trained eye) -> repair (Look's rewrite, cut, 50 own captions; Check verifies) -> action step -> once.py. cocodev: CHAIR_i 4.15 -> 1.68, U 5.25, of which 3.70 beyond the word and action steps. Judge against the draft: 200 better / 25 worse on changed captions. But in RANDOM captions any fault falls only 25% -> 19% on COCO and 26.8% -> 24.9% on Flickr8k.
- 38 faults left in 200 random COCO captions: 26 were never asked about (9 things outside the 80 objects, 8 numbers, 4 verbs, 3 language, 2 attributes), 4 asked and believed, 6 arguable (`explore/genel/kalan_hata/NOT.md`).
- Look adds no measurable gain to repair in four separate jobs (`explore/flickr/look/NOT.md`); it explains and is measured. CEM+ as main writer loses 21/54 (`explore/flickr/retell/NOT.md`); a new training waits on the GPU.
- Silence of five captions is not absence: 58 of 76 unmentioned things were there (`explore/flickr/check/NOT.md`). A Flickr8k-only Check is being trained now.
- Untrained eyes with thresholds per object reach AUROC .94 (`explore/genel/supheci/NOT.md`).
- "say" (`explore/genel/ilk_ilkeler/NOT.md`): among believed repairs take the one that fits the picture best. Passed on cocodev 41/25/40; its Flickr8k round is pending. A whole-caption fault detector missed its bar, .74 of .75.

**House rules**
- Flickr8k test and COCO test (`coco0`-`coco4`) stay unopened. Fitting and exploring: cocofit, Flickr8k half B. Checking: cocodev, Flickr8k validation (read several times already; say so).
- Write your expectation and your stopping rule (BEKLENTI.md) before you see a result. Report failures plainly. U, CHAIR and CIDEr have each misled us; a blind judge decides. An AI judge is called an AI judge.
- Work only in your folder `explore/dalga2/<name>/`, temporary files in a subfolder there. Change no shared file; propose changes as a patch. No commits. No labelling by the team.
- **The Astra judge has no quota until 14:22.** Do not call it. Prepare the sheets (`judge_distinct.py make TAG ...`, TAG begins with your folder name, at most 120 images) and give the command; the main session runs it. Do not score your own captions as if you were blind.
- Stored files on the CPU (`LCR_DEVICE=cpu .venv/bin/python`), scripts of about a minute, OMP_NUM_THREADS=2: five others are working. If you really need a model on the Mac, first `mkdir /private/tmp/claude-501/lcr_model_lock` (if it exists, wait), at most 5 minutes, then `rmdir` it. GPU work: an unattended script under 30 minutes (pattern `explore/flickr/retell/run_rt.sh`), tested without a GPU.
- About 40 minutes. End with NOT.md: the answer first, numbers with their files, what the main session should run or change, what could be wrong. "Nothing worth changing" is a good answer if the numbers say so.
