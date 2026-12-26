# First principles: written BEFORE any computation (25 Dec 2026, 09:28)
**What the system is for:** a reader should get a caption with fewer false statements. The unit the reader sees is the CAPTION, not the object word. So the honest target is "share of captions with at least one fault" (AI judge: 25.0 -> 19.0 % on 200 random dev images), not CHAIR.

**Questions asked today:** draft: "which words are likely?"; Check: "is this object there?" (direct); actions: "this verb or one that excludes it?" (direct); choice among believed candidates: "smallest change / most probable for the captioner" (INDIRECT: the captioner is the one that was wrong). 91 % of the captions are never asked anything beyond their 80 objects and some verbs.

**Directions**
A. Choice asked directly: "which of these sentences would people say of this picture?" The word eye predicts, for 1,000 words, the share of people who use it. Its test (2) in the protocol (23:25, "tek havuzda seçimde") has no result anywhere. Score a sentence by its words' predicted use, for EVERY image, not only doubted ones. Bound: oracle CIDEr of the stored candidates.
B. Whole-caption Check: combine everything that is stored (object belief, word use, ?verb, things, boxes, captioner's probability) into one "does this caption contain a fault?". Bound: remaining 38 faulty of 200.
C. Counts: 12 of 200 captions, seen by boxes (AUROC .92), never repaired by "say it and go on", the way that made actions work (swap 35/36, say 50/18). Bound: -6 points of faulty captions.
D. Better captioner instead of a repair (several captioners' drafts, Check picks the draft). Bound from the five stored captioners.
E. Threshold .5 on P: price of a wrong word against a right one; bound from stored beliefs.

**Expectations.** A: CIDEr on all images +.03 or more with 5 stored candidates; the judge does not lose. Dropped if CIDEr interval includes 0 on cocofit, or a blind judge finds better <= worse on the changed captions. B: AUROC on the 200 random captions >= .75 to be useful; dropped under .70. C: at most 1-2 % of captions, only if A does not already cover it. D: known literature; only a bound. E: no gain.
A is a choice rule fitted on cocofit (weights), checked on cocodev once. The word eye was trained on human captions of train2014, so CIDEr may rise through style alone: therefore the judge decides, not CIDEr.

## After the CIDEr numbers on cocofit (tmp/choose_fit.txt, tmp/deep_fit.txt), BEFORE any blind judgement
Rule "say": among LCR's caption and the captioner's own 50 captions (Check believes every object, no verb under .2, real words, at least 5 words, no cut-off end), the largest log(eye score + .05) + log-probability. Weight 1 = plain product; it was also the best of 0, .25, .5, 1, 2, 4 on these 540 cocofit images (doubted in some draft, so harder than average): CIDEr +.138 [.096; .179].
**Judge 1** (Astra, JUDGE.md, TAG ilk_ilkeler_say): 100 random ones of the cocofit images on which "say" differs from LCR; arms B0 / LCR / say.
**Continue** only if say against LCR: better > worse AND interval of the mean above 0 AND absent objects do not rise. If it fails, CIDEr rose through COCO style and the idea is reported as a trap, not as a gain.
Expectation: better about 45, worse about 30.

## Judge 1: PASSED (judge_ilk_ilkeler_say.json)
say against LCR 48 better / 20 worse / 32 tie, +.52 [.27; .77]; absent 20 -> 5 (B0 35); against the draft 55/19, +.76. The rule is frozen as written.
**Judge 2, written before any cocodev number of this rule:** same rule, no change, IDF from cocofit. Reading of cocodev once: CIDEr / CHAIR on the images with stored pools; 60 random changed images; and Flickr8k validation (sys_validation pools), 40 changed images. Same condition for the cocodev part (better > worse, interval > 0, absent not higher). Flickr8k is read as a direction only: the eye learned how COCO people write.
Ablations on cocofit (explanation, no choice): no Check, no captioner probability, words shuffled over images (an eye of another picture).

Correction before reading cocodev: the word eye was never run on Flickr8k validation on this Mac (only on the VM), so judge 2 has 100 cocodev images and Flickr8k is left to the GPU script.

## Judge 2: FAILED (judge_ilk_ilkeler_dev.json, dev.json)
cocodev: CIDEr +.154 [.117; .189], CHAIR_i 2.66 -> 2.36, recall 38.7 -> 40.4, but the judge: 33 better / 29 worse / 38 tie, +.13 [-.13; .39]; absent 14 -> 7. By the written condition "say on every image" is NOT taken. CIDEr promised far more than a reader sees.
**Next question (exploration):** the rule spoke on captions that had nothing wrong. Does "doubt first" (as in Check) separate the wins from the losses? Any threshold is chosen on judge 1 (cocofit) only and then read on judge 2 (already seen once: said so).

## What judge 1 + 2 show together (when.py), and direction B with real labels; written before the fault detector is computed
Where the judge itself found a fault in LCR's caption, "say" wins 21/1 (cocofit) and 13/0 (cocodev), +1.8 points; where it found none, 27/19 and 20/29. **The repair works; what is missing is knowing WHEN.** The eye's own score does not know it (rank correlation 0.0).
Two ways to "when": (i) the doubt we have: on object-doubted images only the CHOICE changes (say instead of first-in-order); no new pictures of the pool needed. (ii) a learned question "does this caption say something false?", taught by the stored verdicts of the blind judges (labels of an AI, cocofit only), read on cocodev.
(ii) is useful only if on the 200 random cocodev captions AUROC >= .75 and among the 10 % most doubted at least half are faulty. Else dropped.
My judging budget (200 images) is used up: (i) can only be prepared, with its exam written now, not decided by me.

## The change that is proposed (doubted.py), written after its cocofit numbers and BEFORE its cocodev numbers
Doubt, candidates (Look's rewrite, cut, 50 own captions) and second Check stay. Only the order "first that passes" becomes "the one people would most likely say": log(eye score + .05) + log-probability. cocofit: CIDEr on doubted images +.166 / +.237 / +.415 (beam / n1 / n2).
**Judge 3 (to be run by the caller, my 200 are used):** every changed doubted caption of cocodev beam + GIT, arms B0 / LCR / say, Astra, JUDGE.md. **Take it only if** say against LCR: better > worse, the interval of the mean above 0, and absent objects not more than LCR's. Otherwise the present order stays. cocodev is read once with this rule; no variant is tried there.
Expected: about 45 better / 25 worse; Look's rewrite is chosen less often than today, so Look's share in the text falls (say so in the report).

## Fault detector: DROPPED by the written condition (tmp/fault_eye.txt)
200 random captions: AUROC .737 (logistic) / .743 (boosting), needed .75; among the 20 most doubted 9 / 11 are faulty (needed 10). A near miss, no second try. (AUROC .80 on all cocodev verdicts is flattered: drafts chosen because they were wrong.)
