# Direction Z: look closer (pre-registration, 2026-12-23)

Written before any zoomed encoding was computed. Results go below the line at the end; nothing above it changes.
Not repeated here: the blanking test of explore/decoding (remove the box). Here the box is magnified and added.

**Hypothesis.** An object word that is right gains (or keeps) probability against its rivals when the frozen captioner also sees Look's box
enlarged; an invented word loses it. If so the same view can steer a rewrite, with no training.
**Doubt written down first.** Flickr8k images are at most 500 px wide and BLIP reads 384, so a crop adds little new detail; it mainly gives the object
more patches. COCO images (640 px) gain more. The largest boxes gain nothing. Look's box is where the captioner looked when it wrote the word, right or wrong.

## Views
Square crop around the box, side = longest box side x margin (1.2 or 2.0), at least 96 px, shifted to stay inside the image, padded with the mean colour
only if the image is too narrow; then the usual BLIP preprocessing. States of the 577 full-image tokens and the 577 crop tokens are joined along the token axis.
| view | box | what it controls |
|---|---|---|
| look | Look's first box | the hypothesis |
| ctrl | same size, elsewhere, least overlap of the two crops, fixed seed | any extra crop |
| other | Look's box for another word of the caption (NaN if none) | any attended region |
| det | the detector's best box for the claimed word | is the captioner's own attention needed? |
| whole | the whole image, padded square | a second encoding without zoom |
| dup | the full tokens twice | **predicted to change nothing at all**: decoder cross-attention has no positions on the image side, so softmax over a doubled key set gives the same average. Checked numerically, then dropped |

## Readouts for a claimed word (first word piece, as in scripts/21)
R1 joint: log p(word | draft prefix, full + crop). R2 crop only, draft prefix, log-share of the word among the first pieces of all vocabulary classes.
R3 crop only, neutral prefix "a photo of a", same log-share. The chosen readout under a view is the one feature that view adds to a gate; the full-image value is in the base.
Base = the five signals of today's gates (detector margin, sample share, lp, visual gain, entropy).

## Test P (planted, clean labels; also the only place where margin and readout are chosen)
Claims on B_fit whose class at least 3 of 5 references mention and the detector supports. Rival = the strongest class (by the FULL view, draft prefix) of the same vocabulary
group that no reference names and that is not a synonym set member the references use. 2AFC gain G(view) = [log p(true) - log p(rival)] under the view minus the same under full.
**Look carries identity if** G(look) - G(ctrl) > 0, 95% image bootstrap. Margin and readout with the best 2AFC accuracy averaged over look and det are fixed for test N.

## Test N (natural claims; B_fit; claims LCR-S may touch)
Labels: (1) **AI judge** (one judge, Claude, not human): the 132 existing fit-half labels plus a new blind sample judged before any score is joined; cal-half labels are not used.
(2) reference mention, an automatic proxy known to mislead (about 17% of proxy-wrong claims are wrong).
**Primary measure:** AUROC of base + look minus AUROC of base, and minus base + ctrl, AI-judge labels, out-of-fold ridge logistic (5 image folds), image bootstrap.
Secondary: the same on the proxy; single readouts; det and other in place of ctrl; boxes under 15% of the image.

## Test W (rewriting; B_fit; AI-judged claims)
For a doubted word: beam from the draft prefix before the word with full, full + look, full + ctrl, full + det. No word is banned: the view itself must do the work.
Counted: wrong words that disappear, right words that disappear, and (blind, image in view) whether the new caption has a new wrong object.
Choice among draft / cut / S4 substitute / regeneration by mean token log-probability under each view: AUROC of [best alternative - draft] for wrong against right claims.

## Attention accounting
Share of cross-attention mass on the crop's 577 tokens at the word, by layer; the share on the crop's CLS; effect of dropping the crop's CLS.

## What would make us drop it
- P fails (interval of G(look) - G(ctrl) includes or is below 0): Look's zoom carries no identity; stop, no GPU hour.
- N: base + look is not above BOTH base and base + ctrl (point estimates, on the AI labels and on the proxy): the pilot advises against the GPU hour for (a).
- W: full + look removes no larger share of wrong than of right words, or adds as many wrong objects as it removes: no regeneration arm on COCO.
- det at least as good as look: the honest sentence is "a closer look helps, the captioner's own box is not what makes it help".
The pilot is small. It can stop the direction, it cannot prove it.

---
**Amendment before test W ran (22:35):** the new sentence starts before the noun phrase of the doubted word (article and adjectives are free again),
not directly before the word; "a yellow ball" could otherwise never become "an orange frisbee". Where the phrase cannot be delimited, before the word.

**Choice fixed by test P, before test N was scored (22:40):** margin 1.2, readout R1 (joint). The accuracy rule was nearly blind: R1 is at 99.6-100% for every
view, because these words were chosen by the captioner in the first place. R2 and R3 are therefore reported beside it as description, not as the primary measure.

## Pilot results (B_fit; files in out/)
- P (`result_P.txt`): passes. Margin 1.2, joint: look - ctrl +0.400 [0.313, 0.491], look - det +0.032 [-0.003, 0.067], n = 300 claims.
- N (`result_N.txt`): AI labels (43 wrong / 154 right): look - base +0.016 [-0.004, 0.038], look - ctrl +0.018 [-0.004, 0.040]. Proxy (200/200): +0.007 [0.000, 0.014], +0.007 [0.001, 0.013].
- W (`result_W.txt`, `result_W_judge.txt`): full + look drops 14 of 43 wrong words and 7 of 60 right ones; wrong objects removed 15, added 0 (AI judge); look - ctrl -0.163 [-0.302, -0.023]
  wrong objects per wrong claim, look - det -0.070 [-0.163, 0.023].
- Attention (`attention.json`, 60 claims): the crop gets 52-53% of the mass in every layer whatever it shows; dropping its CLS changes nothing. The decoder averages the views, it does not choose.

## COCO run (pre-registration, 2026-12-23 23:20; no COCO caption, record or probe output read)
**Claims.** Draft words LCR-S may touch AND COCO can judge (CHAIR list). Label: in the instance annotations or a reference. Margin 1.2, readout joint, fixed by the pilot.
**Texts per claim (made before any label is opened).** cut = `lcr.subtract`; re_look / re_ctrl / re_det = beam search from before the doubted phrase under full + that crop, no word banned.
**Gates** (`trust.fit` on cocofit0-2, act when P(right) < 0.5): base = five signals; look = base + look/joint; ctrl, det the same with their crop; gone = look + "the word disappears in re_look".
**(a) Witness, primary on dev:** AUROC look - base and look - ctrl, 95% image bootstrap. Yes: both intervals above 0. No: upper end of look - base below +0.01. Otherwise unclear. look - det decides whether the
captioner's own box is needed.
**(b) Captions.** At most one edit per caption, the most doubted claim.
| system | gate | operation |
|---|---|---|
| Z-base | base | cut (no zoom anywhere) |
| Z-cut | look | cut |
| Z-re | look | re_look if the doubted word is gone in it, else cut |
| Z-rectrl, Z-redet | look | as Z-re with the other crop: **controls**, kept in out/ so that scripts/58 can never select them |
Every system has an `@rand` twin: the same operation on a random claim of the same vocabulary group, one per image, as many captions as were changed.
U and CIDEr as in the protocol. Look earns a role only if U(Z-re) - U(Z-rectrl) > 0; better than the detector's box only if U(Z-re) - U(Z-redet) > 0 (95% intervals).
**Stop.** Out-of-fold on cocofit (5 image folds): dev is not opened if neither Z-cut nor Z-re has U > 0. The main arm is the one with the larger out-of-fold U. Dev is read once.


**Amendment (main session, 22:53, before any COCO output of this route):** the random twin draws from all eligible claims, flagged ones included
(explore/redteam/REVIEW.md, F3). Dev is not opened by this script any more (FIT_ONLY=1): cocofit decides, and the combined system reads dev once.

## Amendment 2 (2026-12-23 22:55; written before any "in" text was generated; no COCO output read)
**Hypothesis.** The free rewrite (re_look) also changes words nobody doubted. Taking only the replacement for the doubted phrase keeps what the crop corrects and leaves the rest of the draft, word for word, as it was.
**Rule (in_look; in_ctrl and in_det are the same with the other crops).**
1. Slot = the noun phrase of the doubted word (lcr.subtract.phrase) and the prepositions right before it. A subject keeps its determiner and adjectives: only the noun is the slot. No delimitable phrase: no replacement.
2. Five beams from the words before the slot under full + crop. **If the best beam names the doubted class again, the word has won: no replacement** (the same test as re_look).
3. From each beam that does not name the class, only the words that fill the slot: [preposition] + determiner, adjectives, noun(s), with an "of" phrase if there is one. They are joined with the untouched rest of the draft.
4. Refused: no noun; same vocabulary class or a WordNet synonym (a renaming keeps the claim); a noun, or a non-person class, the rest of the sentence already names; a subject whose number changes; article a/an that does not fit;
   a doubted class or lost claim after re-extraction; a remainder that starts with a complement of the old noun ("of", "that"). A coarser or neighbouring name ("object", "pole") is allowed: only the image can say if it is wrong, and it is counted when judging.
5. Among the joined captions and the safe cut, the highest mean token log-probability under the same full + crop view; a joined caption more than 0.5 nat/token (LCR-S's constant) below the draft does not count. None left: the cut; no cut: the draft.
**Pilot.** The 103 judged claims, plus 40 fresh B_fit claims never judged, not named by a reference and doubted by the existing belief gate (P < 0.5), which is closer to use. Every arm is compared as the system would use it, with its fallback to the cut:
cut, re_look, in_look, in_ctrl, in_det. Judged blind to the arm (AI judge, Claude, not human): wrong objects removed and added, right objects lost, unrelated part changed, false or broken sentence.
**Drop it if** in_look removes clearly fewer wrong objects than re_look (95% interval of the difference in net wrong objects excludes 0) and has no fewer captions with an unrelated change, a false statement or a broken sentence.
Clarified before the run: two words of different vocabulary classes are never treated as synonyms (WordNet calls a motorcycle a "bike").
**Result (B_fit pilot, 23:01; `out/result_in.txt`, 143 claims, AI judge, not human).** in_look kept: against re_look the net wrong objects removed are equal (+0.000 [-0.021, 0.021]), fewer right objects are lost
(-0.084 [-0.141, -0.034]) and fewer captions are unclean (-0.105 [-0.156, -0.057]; 0 unrelated changes by construction). Against the cut +0.042 [0.000, 0.085]. **Against the same edit with a crop from elsewhere
+0.007 [-0.041, 0.050]: in this form the pilot does not show that Look's place matters.** `Z-in` joins the main arms on cocofit; `Z-inctrl` and `Z-indet` are controls. Look earns a role for Z-in only if U(Z-in) - U(Z-inctrl) > 0.

