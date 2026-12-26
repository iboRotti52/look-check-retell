# Sceptic: what is wrong before the freeze (25 Dec 2026)
**Answer.** The numbers are right and I found no leak. Two conclusions are not right as written, and the final run has gaps to close before the freeze. Test captions, labels and pictures were not opened; from the test splits I read only image numbers and file names.

## 1. The primary test on COCO test can be passed without Check, Look or Retell
`docs/RETELL_S4_PROTOKOL.md`, "Sade final": primary = U of LCR > 0. Replacing the string "giraf" by "giraffe" in the drafts, and nothing else, already gives **U 1.45 [0.95; 2.00]** on cocodev while CHAIR_i stays the same. CHAIR does not recognise "giraf"; 35 of the 52 broken words are this one.
**Fix, no code:** primary = LCR minus `@words` > 0 (dev **3.70 [2.55; 5.00]**). exam.py already writes it as `LCR@words` -> `LCR_U_minus_this`. Report U 5.25 as the total, 1.55 of it from spelling and actions.
Reproduce: `tmp/more.py`.

## 2. "The untrained Check is no better than none" comes from our calibration, not from the model
`eye_curve.py`, `system()` and `read()`: every Check gets one scale and one offset for all 80 objects. The trained eye has learned an offset per object, OWLv2 and plain SigLIP 2 have not. With a scale and offset per object, fitted on cocofit pictures only and tested on cocodev (beam and GIT claims for AUROC, beam for U):

| Check | AUROC, one scale | AUROC, per object | U on dev, no action step |
|---|---|---|---|
| words only | - | - | 1.60 |
| OWLv2 | 0.814 | 0.937 | 1.55 -> 2.5 |
| SigLIP 2, untrained | 0.849 | 0.936 | 1.60 -> **3.05** (1,000 labelled pictures: 3.05-3.15) |
| eye, 1,000 pictures | 0.942 | 0.957 | 3.05 (stored) |
| eye, 4,000 | 0.967 | 0.971 | 4.95 (stored) |
| eye, 78,783 | 0.993 | 0.993 | 5.40 -> 5.50 |

The untrained backbone with 160 fitted numbers equals the eye trained on 1,000 pictures (AUROC difference [-0.03; 0.015], 3,000 calibration pictures). Training pays clearly from about 4,000 pictures. Also, every arm of the curve used the labels of 3,000 more pictures for its calibration, so "1,000 labels" is 1,000 + 3,000.
My U is from stored candidates: 6 of the 41 doubted captions (OWLv2: 14 of 52) had none and stayed drafts. I expected nothing in writing before this one; it is a check made after seeing the curve.
Reproduce: `tmp/curve2.py`, `tmp/curve3.py`.

## 3. The final run
- **GIT on COCO test gets no action step.** `colab/run_exam.sh:33` runs only eye_system.py on `{}-git`; `lcr_rows.rows("coco0-git")` then stops for lack of `verb_coco0-git.json`. The 200/25 (beam + GIT) could not be repeated on test. Fix, after line 33: `each lawverb python explore/learned/verb_system.py --stems {}-git`.
- **The test judging is not written down in code.** `final_judge_flickr.py:9` is fixed to validation and to output/reh_exam. The number of images, the judge and the reading for COCO test are not in the protocol. Nothing of the judging is frozen. Fix: a split argument, and add final_judge.py, final_judge_flickr.py, final_read.py, judge_distinct.py, astra_judge.sh, JUDGE.md to the frozen list.
- **Today's files never ran as one package.** exam.py and verb_system.py differ from the last package (exam_job.tgz, 03:44); the trained rows on Flickr8k are new since 09:30 and have never run on validation. My CPU replay of every stored decision on cocodev, five captioners, agrees with today's code (broken words, object doubts, chosen repairs and action doubts all the same; actions on Flickr8k could not be replayed, the action eye's output for validation is not on the Mac). So I expect no surprise there, but the new Flickr part needs one `flickr_rehearsal` from the final package.
- **Not in the hashes:** `results/thresholds.json` changes the trained rows if it exists (`lcr/pipeline.py:98`; today it does not exist, so the defaults hold). Add a check that it is absent. `colab/run_exam_setup.sh` is not hashed either.
- **A stale file:** output/reh_exam/results/lcr_exam_flickr_validation.json was scored before the "swim trunks" repair. It holds four captions that the system no longer writes ("a young boy in blue walk on the beach"). Changed 63 -> **59**, CIDEr 0.9836 -> **0.9847** (draft 0.9793). The judging used the right captions. Score it again before the report reads it.
- 62,615 stored captions (drafts and samples) through the text steps: no crash.

## 4. The judge is not voting for style
New control (tag `supheci_rand`, Astra, 200 images, expectation written first in BEKLENTI.md): the same writer rewrites a word that Check believed, mixed with real repairs.

| against the draft | n | better / worse / tie | mean score |
|---|---|---|---|
| real object repairs | 88 | **64 / 8 / 16** | +1.25 [0.97; 1.52] |
| random rewrites | 112 | **22 / 60 / 30** | -0.62 [-0.89; -0.36] |

A taste for the writer's second sentence would have helped both. This was Astra; the first judge (Claude) was not given the control.
Stored labels agree: no full stops, capitals or repeated captions give a system away; text alone finds the repair in 62% of the pairs, and that guess does not go with the score (r = 0.05); length has no effect; LCR printed first 91/8, second 72/15.
200/25 by step: objects 114/9, actions 48/13, spelling 38/3. Where COCO labels say our doubt was wrong (32 pairs) the judge still says 15/4: partly labels that are too generous ("dining table").

## 5. Recomputed with my own CHAIR code (`tmp/chair2.py`, `tmp/recompute.py`)
Mine / stored: CHAIR_i 4.18 -> 1.72 / 4.15 -> 1.68; U 5.25 / 5.25; onepool 5.55, elsewhere 5.30, no Look 5.20, pool 5.15, cut 2.10, words 1.55, without the word step 3.65, random -1.30, all equal. B0+ 1.10 / 1.05; CEM+ -1.00 / -0.90, CHAIR_i 3.57 / 3.51. Five captioners: U equal in all five. Label curve: U equal in all 13 runs. All judge counts equal (200/25/75, 139/22/40, 68/12/20, 83/18/25; random 200: 25.0% -> 19.0%, 13 repaired, 1 spoilt).

## 6. Leaks: none found (`tmp/leak.py`)
By Flickr photo number: COCO test, dev and fit against train2014 (80,954 of its 82,783 pictures have a known number): 0. Test, dev, fit among each other: 0. Flickr8k validation and test in COCO: 0. Flickr8k train: 6 photos, 3 in half A. Unchecked: 1,829 train2014 pictures; different photos of one scene.
All of cocodev lies in val2014, and 1,541 of its 2,000 pictures are outside COCO val2017. A captioner trained on COCO 2017 train would have seen them; I did not check this for ViT-GPT2. If so, its absolute CHAIR_i is not clean, the paired gain still is.

## 7. docs/SONUC_DIZINI.md: strike and replace
| strike | write |
|---|---|
| untrained backbone 1.60 (= words only) as proof that the gain is not the backbone | "With one threshold rule for all objects the untrained Checks doubt almost nothing. With thresholds per object, set on 1,000 labelled pictures, the untrained backbone reaches U 3.1, as much as training on 1,000 pictures. From 4,000 pictures on, training is clearly better (4.9; all 5.5)." |
| 1k / 4k labelled pictures | add "plus 3,000 labelled pictures for calibration in every arm" |
| "wrong objects fall", CHAIR_i -60%, alone | same sentence: "In 200 random captions a blind AI reader finds an object error in 20 before and 15 after; any error 25% -> 19%." On Flickr8k 26.8% -> 24.9% (protocol, 09:30) |
| "taught evidence is listened to (H4)" | "The right name is written in 38%, a false one in 0%, untold 22%. The gain over untold is 16 points; the proposal asked for 25, so that half of H4 failed." |
| U 5.25 without its parts | "3.70 from Check and Retell on objects, 1.55 from spelling and actions" |

## What could be wrong here
My per-object calibration is one simple design and was tried after the fact. The judge control is one AI judge, 112 random rewrites, dev images. The random rewrite must lose a true object, so it should score lower; it excludes a strong taste for rewrites, not a small one.
