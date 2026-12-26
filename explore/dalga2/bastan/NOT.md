# Starting over (agent "bastan", 25 Dec 2026)
**Answer.** I would build the same Check and a much shorter Retell: **one doubt, one repair**. If anything in the draft is not believed (a non-word, an object, an action), the captioner tells the picture again: 50 own captions and Look's rewrite, and the one is taken that people would most likely say of this picture, among those in which Check believes everything. On cocodev this scores at least as well as the present chain (table). **The blind judge has not seen it**; the sheets and the condition are ready. Until it passes, nothing should change.
I did **not** find a third jump. The simple system has the same doubts as the present one, so it cannot reach the 26 of 38 remaining faults that nobody asked about.

## Which steps I would never have added
Continuing with real words only, the crop as a repair of its own, the cut, the fixed order of repairs, "say the rival verb and go on", at most one repair per caption by kind. They are four answers to one question: what to write once the draft is not believed. They go; the three doubts and once.py stay. Look stays as the record of where the doubted word came from, and its rewrite as the 51st candidate.

## Numbers (simple.json, tmp/simple.txt; cocodev, 2,000 pictures per captioner, read many times before)
| | U | against LCR | CHAIR_i | CIDEr | wrong objects removed / added | right removed / added |
|---|---|---|---|---|---|---|
| ours, LCR today | 5.25 | | 1.68 | 1.0539 | 70 / 0 | 31 / 66 |
| ours, **one repair** (`one_look`) | **6.30** | +1.05 [0.35; 1.85] | 1.71 | 1.0668 | 71 / 2 | 33 / 90 |
| ours, without Look's rewrite (`one`) | 6.25 | +1.00 [0.30; 1.80] | 1.74 | 1.0651 | 71 / 3 | 33 / 90 |
| GIT, LCR today | 3.95 | | 1.37 | 1.2933 | 64 / 0 | 24 / 39 |
| GIT, **one repair** | 4.25 | +0.30 [-0.25; 0.90] | 1.37 | 1.2923 | 64 / 0 | 31 / 52 |

- **The extra U is recall, not fewer wrong objects.** Read it as "equal and simpler", not as "better".
- Against `words` (the primary test): +4.75 [3.30; 6.20] ours, +4.05 [2.70; 5.45] GIT; LCR today 3.70 and 3.75 in this file.
- **The doubt does the work, not the choice:** the same repair on pictures that nobody doubted gives U +12.9 per 100 (ours, 311 pictures) and -2.9 (GIT, 382); CIDEr goes up for ours, down for GIT.
- By kind, U per 100 doubted, LCR -> `one` (ours): words 61.5 -> 71.2, objects 85.1 -> 93.1, actions 0 -> 17.6.
- Look's rewrite adds +0.05 / +0.10 U: again nothing measurable.

## What I tried as the third question (BEKLENTI.md, bars written first)
| question | result | bar | verdict |
|---|---|---|---|
| One eye for everything, taught only by what people wrote (no boxes): the word eye as object Check | AUROC .968 / .966 (object eye .993 / .993); U 5.90 ours, 2.50 GIT (LCR 5.25, 3.95) | .975 | **failed**; the object eye stays. On ours its doubts are clean (59 of 71 wrong; object eye 71 of 89), but it misses more. For the report: with a teacher that never saw a box, CHAIR_i still falls 4.15 -> 2.24 (ours) and 3.45 -> 2.20 (GIT), so the gain is not only the metric's own boxes taught to Check. Its one scale and offset were fitted on cocofit labels, which do use boxes |
| Numbers: "of the people who give a number, how many give yours?" | exam .856 (15 wrong of 46); 200 random captions .75 (7 of 37) | .85 | **dropped**; plain share does the same on the exam (.854) |

## What the main session should run
1. After 14:22, 120 captions, 30 sheets (40 random ones per kind of doubt, ours and GIT mixed):
   `bash explore/learned/astra_judge.sh bastan_one && .venv/bin/python explore/dalga2/bastan/read.py`
   read.py prints CONDITION. **Take the simple system only if** (weighted by how often each kind occurs) worse - better <= 10 % of the captions, absent objects not more than LCR's, and no kind with worse > 2 x better. A kind that fails keeps its present repair.
2. If it holds: one new GPU step after verb_system.py, `python explore/dalga2/bastan/pools.py stems <stems>` (50 captions for drafts doubted for a word or an action; about 3 s a picture on this Mac), and `simple.rows(stem)` instead of `lcr_rows.rows(stem)` in exam.py, with `one_look` as the system and `one`, `one_elsewhere` as controls. simple.py, pools.py, say.py and say_idf.json go into the frozen list. Then one rehearsal and a Flickr8k validation judge: the 200/25 and 139/22 belong to the present chain.
3. If there is no time for step 2 before the freeze: keep the present chain. The shorter one is easier to explain, not more truthful.

## What could be wrong
- **Actions are the risk.** On cocofit own captions lost to "say the rival and go on" (39/27 against 50/18, against the draft). There the captioner chose; here the eye chooses. That may not be enough.
- The choice pays for common words, so details may go ("two giraffes" -> "a giraffe"). U and CIDEr do not punish this; the judge can.
- The word eye learned from COCO captions; on Flickr8k this system was never run.
- The pools for words and actions were drawn on this Mac, the others on the GPU: same seeds, other random numbers. The GPU run will give slightly other captions.
- One picture (cocodev0_0206) is missing on this Mac and has no pool; in the table its draft stays.
- The word eye row was computed although its bar had failed, and is said to be so.
- On every printed picture `one` and `one_look` are the same caption (where they differ, `one_look` equals LCR), so the judge says nothing about Look.
- My first run wrote one_eye.json and tmp/need.json into explore/genel/ilk_ilkeler by mistake; both were moved here at once, nothing there was replaced.
- Tested: test_simple.py passes (`rows()` gives exactly the printed captions; undoubted drafts are untouched); the drawing code of pools.py, rewritten after the pools were stored, returned the same captions for one picture. Its `stems` mode has not run from end to end, and nothing has run on a GPU.
