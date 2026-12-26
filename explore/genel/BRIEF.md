# Whole project, no fixed topic (brief for three agents, 25 Dec 2026)
CS415 project Look-Check-Retell: a captioner writes, Look finds the place a word came from, Check looks whether the word is true, Retell tells the caption again. Start with `docs/SONUC_DIZINI.md` (every number and its file), then the newest entries of `docs/RETELL_S4_PROTOKOL.md`. The core idea and the plain logic should stay; everything else is open. The method is frozen on Saturday morning (26 Dec), then the test sets are read once. Report, demo and video follow until 31 Dec.
What has moved this project most was thinking, not trying: count what is lost, ask which question the system should really be asking, then repair the cause in the simplest way.
**House rules**
- Flickr8k test and COCO test (`coco0`-`coco4`) stay unopened. Fitting and exploring: cocofit, Flickr8k half B. Checking: cocodev, Flickr8k validation (already read several times; say so).
- Write your expectation and when you would drop the idea before you see a result. Report failures plainly. U and CHAIR have misled us; a blind judge decides. AI judge = AI judge.
- Work in your own folder `explore/genel/<name>/`, temporary files in a subfolder there. Change no shared file; propose changes. No commits. No human labels from the team.
- The Mac has 16 GB and another agent is running a model: use stored files on the CPU (`LCR_DEVICE=cpu .venv/bin/python`). For GPU work hand over a script that runs unattended in under 30 minutes (pattern: `colab/run_flickr_eye.sh`), tested as far as possible without a GPU.
- Cheap blind judging by another model family: `judge_distinct.py make TAG texts.json arms...`, then `explore/learned/astra_judge.sh TAG`; at most 200 images per agent, TAG starts with your folder name.
- About 40 minutes. Finish with NOT.md: answer first, numbers with files, what I should run or change, what could be wrong.
