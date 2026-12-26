# Route 3: does Look do measurable work in the correction? (pre-registration, 2026-12-23)

Written before any COCO caption, record or probe output existed for this route. Results go below the line at the end; nothing above it changes.
Already known: on half B a reference/VQA-proxy analysis (explore/evidence/look_control.py) found no demonstrated role for Look, with few
wrong claims; the DROP belief uses image-wide detector evidence only.

**Question.** S4 contradicts a claim only when the image-wide score is low, and LCR-S reads the same margin. So today Look cannot change a
deletion. Does the box Look chose carry information about "this object is not here" that the current signals lack?

**Data, unit, label.** As in route 2 (explore/evidence/PLAN.md): claims LCR-S may touch (`subtract.eligible`) whose word is a COCO object in the
CHAIR list; `wrong` = in neither the instance annotations nor any reference. Fit: cocofit0-2 (3,000 images). One comparison: cocodev0-1 (2,000).

**Look box.** The first box of the S4 record: chosen from the captioner's cross-attention without using the claimed class.

## Test 1 (causal): blank the box in the pixels
Re-encode the image with a box filled and read the drop E = log p(word | image) - log p(word | filled image) at the word's first piece, draft prefix
fixed. A named object that is there should need its own region; an invented word should come from context.
Boxes: Look's; two same-size boxes elsewhere (least overlap with it, fixed seed); the detector's best box for the word; two same-size controls of
that box. Primary fill: mean colour of the pixels outside the box. Second fill (robustness only): heavy blur.
## Test 2 (detector at Look's box)
Class score at Look's boxes R beside the image-wide X. Controls: R at the boxes Look chose for ANOTHER word of the caption; R at as many random proposals.

**Models.** `lcr.trust.fit`, P(claim right), fitted on cocofit, act when P < 0.5 (removing a wrong object +1, a right one -1). Never refitted on dev.
base = detector margin, sample share, word log-probability, visual gain, entropy.
| arm | added to base | role |
|---|---|---|
| look | E(Look box), mean E(its controls) | test 1 |
| ctrl | the two control drops of Look's box | same blanked area, no attention: general fragility |
| det | E(detector box), mean E(its controls) | is attention needed, or would any object box do? |
| region | X - R at Look's boxes | test 2 |
| region_other / region_rand | X - R at another word's boxes / random proposals | controls of test 2 |
Rows with a missing feature (no second word, say) are dropped from every arm of that test, so arms always share claims.

**Validity check (not the answer).** For right claims, mean E(Look) - mean E(controls) > 0 with the interval above 0. If not, Look's box is not where
the captioner gets the word from, and that is the finding.

**Primary outcome.** Dev AUROC gain. Two tests, so 97.5% image-bootstrap intervals (2,000 resamples, models fixed).
- **Signal yes:** (arm - base) and (arm - its control) both above 0: look vs ctrl, or region vs region_other.
- **Attention specifically:** in addition look - det above 0. If only det helps, the honest sentence is "a region helps, the captioner's own does not add".
- **Correction yes:** in addition the net gate count 100 (wrong flagged - right flagged) / images beats base, interval above 0.
- **No:** the upper ends of (arm - base) are below +0.02 for both tests. We then write that Look explains and displays but does not improve the correction.
- **Unclear:** anything else. A test with fewer than 100 wrong dev claims cannot give a yes, and there is no "no" unless both tests have 100.
  Unclear is reported as unclear, never as "no".

**Sample size.** All available images; the number of wrong claims is unknown until the records exist and is reported first.

**Secondary (described, no yes/no):** blur fill, single-signal AUROCs, look box = detector box share and results where they differ (IoU < 0.5).

**Output on dev, only after "signal yes".** `S-look` (base + look, or base + region) and `S-lookbase` (base, same labels, same fit), each through
`subtract.edit`, with `@rand` twins, scored by scripts/55. The difference between the two is Look's contribution to finished captions.

**We stop if** the validity check fails, or the answer is "no": no S-look output is made.
**Not tested.** Duplicates ("a brown dog", other dog elsewhere): COCO has no attribute labels for our drafts. Naming from Look's box: LCR-S writes no new
word. Which phrase to cut: the caption itself fixes the word's phrase.

---
