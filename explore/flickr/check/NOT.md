# Check from Flickr8k alone: the second version (agent "check", 25 Dec 2026)

## Answer
Flickr8k has enough positive labels for a good Check. What it lacks is honest negatives: "nobody says it" is mostly NOT "it is not there". Version 2 therefore asks about 96 things of the captioner's own vocabulary (not COCO's 80), gives silence little weight, takes a said rival as evidence against, and asks for man/woman/boy/girl which word people would use. The script is ready and tested on the CPU; **it has not been trained, so nothing here shows that version 2 is better than version 1.** The pilot supports lighter silence, but not cleanly (below).

## Numbers
| | | file |
|---|---|---|
| Things named by our 3,000 half-B drafts | 6,537: said 5,334, near word 439, silent 579, rival said 185 | out/counts.json |
| Unsaid ones that are COCO objects | 334 of 1,203 (28%); validation 110 of 377 | out/counts.json |
| Most often unsaid | shirt 168, man 100, woman 63, jacket 52, toy 46 | out/counts.json |
| Really there although nobody says it (blind reader Astra, 159 images, settled cases) | near 55/59, silent 58/76, rival 13/22 | out/silence.json |
| The same from COCO's human boxes and our COCO drafts | 232 of 489 unsaid objects are there (47%); with a said rival 52 of 132 (39%) | out/silence_coco.json |
| Really absent among the unsaid | 31: person word 5, other COCO object 10, outside COCO 16; by answer silent 18, rival 9, near 4 | out/errors.json |
| Estimate for half B | about 243 absent and unsaid things, 3.7% of the claims | out/errors.json |
| What version 1 learns as absent (COCO objects, no person word) | 11 there, 10 absent | out/errors.json |
| Labels per object (COCO eyes, 1,000-4,000 images) | 20-50 pictures: median image AUROC .98 | out/few.json |
| Flickr8k things said by two or more in at least 20 pictures | 83 of 96, covering 98% of our claims | out/few.json |

- **Can Check learn from the captioner's own mistakes?** Not as its only teacher: about 240 absent things in all of half B, spread over dozens of words, and nobody has marked which ones. They serve to calibrate and to leave doubtful cells out.
- **Rivals** work for nouns but are weaker than I expected: they cover 9 of the 31 absent things.

## Pilot (out/pilot.json): linear probes on frozen BLIP features, only the labels differ
| labels | exam, all (36 of 294 absent) | exam, unsaid only (31 of 157) |
|---|---|---|
| a: unsaid = absent | .669 | .599 |
| c: near ignored, silence weighs .1 | **.742** (c - a: .072 [.022; .133]) | .714 |
| a-: every unsaid cell weighs .1 | .724 (c - a-: .018 [-.032; .070]) | .667 |
| a0: a without the base rate of the thing | .771 (c - a0: -.030 [-.101; .039]) | .733 |
| e: b + our own silent drafts left out, rivals x5 | .679 | .616 |

c passes the bar I had written, and my favourite e did not. The controls, added after seeing c win, take most of the claim away: a with the base rate removed is as good as c. So the gain of c may be balance, not the meaning of silence. On stored COCO eyes that are really trained, removing the base rate gains nothing (out/few.json: 4,000 images .975 -> .973), so the probe does not settle what a trained eye will do. Hence the arm `plain`. On validation c is far ahead of a (.727 against .510), but there the wrong answers are defined by rivals, which c is taught: circular.

## Recommended design (fliceye.py, arm v2)
Same encoder, same training as version 1; 5,500 images of A and B, 500 of B kept.
1. 96 things: said = there (one voice of five weighs .8); near word = no answer; said rival = absent (people .5, since another man may stand behind); silence = absent with weight .1; silent but named by our own half-B draft = no answer.
2. "?man ?woman ?boy ?girl": share of the people who say this word among those who say it or a rival. Doubt below .2 while a rival is at .5 or more (the rule of verb_system.py, not tuned here).
3. Calibration on the 500 kept images, with the share that is really there (.96/.93/.76/.59) as target instead of 0/1.
4. eye_system.py then runs unchanged with things instead of COCO objects.
The weights .1, .8 and .5 are judgement; the pilot does not separate .03, .1 and .3.

## Run
Machine where colab/run_flickr_eye.sh has finished; upload out/check_job.tgz to /content:
`tar xzf /content/check_job.tgz -C /content/job && bash /content/job/explore/flickr/check/run.sh v2` -> /content/job/out/fliceye_v2.tgz
Then the control, `... run.sh plain` -> fliceye_plain.tgz (no captions written). Both resume.
On the Mac, in the project folder: `tar xzf fliceye_v2.tgz; tar xzf fliceye_plain.tgz`, then
`.venv/bin/python explore/flickr/check/fliceye.py score`, `... fliceye.py judge`, `bash explore/learned/astra_judge.sh final_flickr_check`, `.venv/bin/python explore/learned/final_read.py flickr_check`.
In that reading B0 = draft, rerank = today's object step with the COCO eye, LCR = version 2.

## Exam, fixed before any training
1. **Things** (the 159 kept half-B images, 294 settled answers, 36 absent; `score`). Drop version 2 if AUROC < .80, or if fewer than half of the doubted claims are absent. Drop its label scheme and keep `plain` if v2 is not above plain; with 36 absent things a gap under about .05 will not be settled.
2. **Captions** (Flickr8k validation, ours and GIT, at most 200 changed captions, blind Astra). Good means better > 2 x worse against the draft, the bar of version 1. Drop it otherwise. It may replace the COCO eye only if LCR against rerank is not worse than better; it is not expected to win that.
Validation is only checked, never used to choose. Flickr8k test stays closed.

## What could be wrong
- The blind reader is one AI judge. It called 5 of 137 settled said things absent, among them a goat asked as "sheep" (a fault of my word list), so a few "absent" answers are noise.
- The calibration shares come from the same 159 images as exam 1. That can move the threshold there, not the training.
- nouns.py is a hand-made word list, written after reading half-B counts and the validation counts of unsaid words. It was not tuned on a validation score.
- Colours, numbers and verbs are not covered. "a man in a red shirt" with a blue shirt passes.
- Not tested: the real encoder, the real captioner inside `system`, and the running time. v2 should cost about what the training of version 1 costs plus the repairs of two sets; the log prints img/s. If the L4 needs over 30 minutes, set EPOCHS to 3 for both arms.
- `score` compares with version 1 on COCO objects without people if data/cache/learned/curve/flickr_B.npz is there; few claims, descriptive only.

No shared file was changed.

---
# Record, as written during the work
Started 25 Dec 2026. Written BEFORE any count or result.

## What I expect
1. Most wrong nouns of our captioner on Flickr8k are NOT among the 80 COCO objects.
2. Of the draft nouns that no reference names, at least a third are really in the picture (silence is not absence). If it is under 10%, "unsaid = absent" is good enough and version 2 has no reason to exist.
3. A noun together with a said rival ("dog" where people say "cat") is really wrong in more than 80% of cases; plain silence in clearly less.

## When I would drop the idea
- If a rival is said for fewer than a fifth of the really wrong nouns: rivals alone cannot be the negative; something else must be.
- If my own exam (blind AI judge, a proxy) does not separate the candidates, I say so instead of picking a winner.

Images: half B and half A for counting and choosing; validation only for checking. Test unopened.

## After the counts and the blind reading, before the pilot (same day)
Expectation 1: see out/counts.json. Expectation 2 held far more strongly than written (out/silence.json: of the things that our drafts name and nobody says, 76% of the silent ones and 93% of the "near" ones are really there).
**Expectation 3 FAILED:** a named thing with a said rival is absent in 9 of 22 settled cases (41%), not > 80%. Reading the 30 pictures: often another man stands somewhere, while the caption's man is a boy. So for people the presence question itself is the wrong one ("which word would people use here" is right), for things it is the right one.
**Pilot** (frozen BLIP image features of the cache, linear probe for every thing, 5,500 images; images of the exam left out): same features, same loss, only the labels differ.
a: unsaid = absent (version 1). b: near = no answer. c: also silence counts little (weight .1). d: as b, but the target of silence is Chao's estimate of how often a thing is there unsaid. e: as b, but a thing that our own draft names while people are silent teaches nothing, and a rival counts 5 times there.
Read: AUROC on the exam answers (no against yes), and on rival (3+ of 5) against said (2+ of 5) claims of the drafts of validation (automatic proxy). Expectation: e best, a worst. **If no scheme is better than a by .03 on the exam with an interval above 0, the label scheme is not what version 2 should be built on, and I say so.**

### Pilot, first result, and controls added AFTER seeing it
c is far ahead (exam .742 against .669), e is not. My expectation "e best" FAILED. But c differs from a in two things: silence counts less, and there are fewer negatives, which moves balance and base rate of every thing. Controls: **a-** = as a, every unsaid cell weighs .1 (rival and near too); **a0** = a without the thing's base rate (score minus the logit of its frequency); **c0** = c likewise; c3 / c03 = silence weighs .3 / .03; **r** = c with rivals 3 times. If a- is as good as c, the gain is balance and not the meaning of silence.
