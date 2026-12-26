# Yön U: edit only when it raises the expected number of correct objects (pre-registration, 2026-12-23)

Written before any result of this route existed (no half-B dry run, no cocofit, no dev). Text above the line at the end does not change
except by dated amendments.

## Model
A caption is worth V(y) = sum over the objects it names of v(P_o), with v(P) = (1 + L) P - L: a correct object +1, a wrong one -L, silence 0.
L = 1 is the project's measure U, so nothing is tuned. Among the draft and all captions reachable by the edits below, take the one with
the largest V; the draft wins ties. For one word this is keep 2P_c - 1, substitute 2P_j - 1, remove 0. Counting whole captions also charges
a cut for every other object that leaves with the phrase. Edits are applied one at a time, largest gain first, one per claim, until no gain is left.

**P is presence, not mention.** The label is "in COCO's instance annotations or in a reference", what CHAIR and U count; a second run
uses instances only. The captioner enters P only through a coefficient fitted to that label. It enters the wording as a yes/no condition (below),
never as a reward.
**One pair of signals exists for every class, drafted or not:** detector margin m_j = S4's rival-aware logit - tau_j (cached proposals x
class queries), and share s_j = fraction of 10 sampled captions naming j. No class identity is a feature.
- *Drafted word:* P_c = sigmoid(w . [m_c in the whole image, s_c]), ridge logistic (`lcr.trust.fit`). Unweighted, so the intercept carries the
  prior that most claims are right. Same form as S-bel and as Route 2's `belief`; the table reuses Route 2's label code.
- *Substitute, two steps.* (1) sigmoid(w . [m_j, s_j]) on all admissible (slot, class) pairs picks the best j of a slot. (2) The best of many is
  over-optimistic, so P_j is refitted on the picked ones only, from [logit of step 1, logit P_c].
**Admissible j:** thing, same vocabulary group as c (`GROUP`: animal, vehicle, clothing...), has a tau, neither its class nor its COCO object is named
in the draft, and COCO can judge it (or, if not, it is an S4 exclusive rival of c).
**Wording:** the word occurs once and is not part of a compound; number and a/an are repaired; plural-only names (pants) replace only each other;
the edited sentence must yield exactly the intended claims, and the frozen captioner must score it at most 0.5 nat/token below the text it replaces (LCR-S's
constant). Cuts are LCR-S's `subtract`, unchanged. If the best j fails, there is no substitution.
**Classes COCO cannot judge** (mostly clothing): P was never checked there and the blind judge saw real garments deleted, so they are touched only if S4 also contradicts.
**Coarser words** ("animal", "toy") are left out: CHAIR does not count most of them, so they would raise U without being checked.

## Arms (five fits, each with an `@rand` twin)
| system | signals | substitute looked for in | substitution |
|---|---|---|---|
| **U-full** (main) | both | Look's regions of the claim | yes |
| U-cut | both | - | no |
| U-img | both | whole image | yes |
| U-det | detector | Look's regions | yes |
| U-cap | captioner | classes it sampled | yes |

Look's regions are the main choice a priori: the sentence says something about the thing at that place; an object elsewhere would make a false
relation, which U cannot see. Twin: for every changed caption the same operation (cut, or swap to that slot's own best j) on a random claim of the same group and
the same judged/unjudged status that the arm did not edit.
Special cases to be shown by a test: P in {0,1} from S4 gives S4 replace/remove; the old Flickr8k P without substitution gives S-bel, and with S4's veto S-s4bel / S-arb.

## Measures
Fit and all choices: cocofit only, 5 image folds, every number out of fold, edits really made (without the captioner's wording check, which needs a GPU).
Primary there and on dev: U per 100 images = 100 x [(wrong - right) removed - (wrong - right) added]. Also: calibration tables of P_c and of the picked P_j, counts
by operation, right share of written words, and the curve of wrong/right removed and added over L in {0.5, 1, 1.5, 2, 3, 5}; L stays 1 whatever the curve shows.
Dev: scripts/55 and 58, once, all arms together; U-full (or U-cut by the rule below) is the one primary comparison, the others are ablations.

## What makes us drop it
- cocofit: out-of-fold U of U-full not above U-cut -> substitution is dropped, U-cut is main. Fewer than 30 right picked substitutes -> not fitted at all.
- cocofit: U of the main arm <= 0, or not above both S-s4 and S-bel on the same images -> no dev run, negative result.
- dev: U <= 0, or not above its own twin and S-s4, or CIDEr loss above 3% -> the route stops.
- U-det or U-cap as good as U-full: say that one signal is enough. U-img as good as U-full: say Look's place is not shown to help.
- More than 1 in 10 edits read badly in the dry run: fix the wording rules (not P) before the fit; report both counts.

## Dry run
Half-B fit part, label "named by a reference" (automatic proxy; about 17% of proxy-wrong claims are really wrong). It tests code and wording.
It chooses nothing: neither arm, nor L, nor features. S4's taus were calibrated on the same images.

---

## Amendment 1 (2026-12-23, after reading the first half-B dry run; no cocofit or dev output existed)
Read by the author (Claude, not a human judge) in `dryrun_edits_v1.json`, U-full: all 57 captions with a swap, 13 read badly ("reading a camera", "sitting on
books", "a suit and suit"); 40 random captions with cuts only, 3 read badly ("a man down a paved road", "is sitting on looking at", "in white skirt"). That is
above the 1 in 10 written above, so the wording rules change and P does not:
- a substitute must be an *exclusive rival* of the drafted word (S4's sets: two names one thing cannot both carry), no longer any word of its group. A substitution
  is a renaming of the thing the captioner looked at; this makes S4's `replace` an exact special case;
- it must not name a class or object already in the *current* caption (two words had become the same one);
- if COCO judges the drafted word it must judge the substitute too, else a wrong new word would look like a free removal;
- a cut is refused if the sentence loses its verb, puts a preposition before a participle, or leaves a bare singular noun ("in white skirt").
The proxy scores of the first run were on the screen when this was written; they chose none of these rules.

## Dry run after amendment 1 (half-B fit part, 2,365 images; label = named by a reference, automatic proxy; wording check by the captioner off)
From `dryrun_report.json` and `dryrun_edits.json`; the first run is kept in `dryrun_report_v1.json` / `dryrun_edits_v1.json`. Nothing here was used to choose an arm.
- U-full +2.58 [0.97, 4.23]; U-cut +2.33 [0.76, 3.93]; S-bel +2.92 [1.48, 4.31] (its weights were fitted on these images); S-s4 +1.78 [1.06, 2.49].
  U-full minus U-cut +0.25 [-0.21, 0.76]; minus U-img +0.04 [-0.08, 0.21]; minus S-s4 +0.80 [-0.80, 2.41]. No advantage of the one rule over S-bel is shown.
- 17 swaps in 341 changed captions; 9 of the 17 written words are in the references. The picked P_j is too high above 0.7 (16 words, 9 right).
- Blind audit labels (AI judge, stratified sample, so counts and not rates): U-full edited 14 wrong, 16 correct and 9 unclear words.
- Second reading (author, not blind): all 17 captions with a swap, none reads badly; 45 random captions with cuts, 2 do ("sitting at one", a doubled clause).
