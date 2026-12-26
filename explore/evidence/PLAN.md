# Rota 2: is this claim wrong? — gate fitted on human object labels (pre-registration, 2026-12-23)

Written before any cocofit or dev output existed or was read. Results go below the line at the end; the plan above it does not change.

**Data.** cocofit = the 3,000 Karpathy val images that dev does not use (shards cocofit0-2). Disjoint from dev and test by COCO image id.
All fitting, model choice and thresholds: cocofit only. Dev: one comparison, one gate plus its `@rand` twin. Test: never read here.

**Unit and label.** One draft claim that LCR-S may touch (`subtract.eligible`: thing, not skipped, tau known) and whose word is a COCO
object under the CHAIR synonym list. `wrong` = the object is in neither the human instance annotations nor any reference caption,
i.e. exactly what dev's U counts. Sensitivity label: absent from the instance annotations only. Classes outside the 80 have no label
and are never counted as right or wrong.

**Models.** Ridge logistic (`lcr.trust.fit`, same as today's gates), P(claim is right), act when P < 0.5: removing a wrong object is +1 and
a right one -1 in U, so 0.5 is the threshold U implies and is not tuned.
| name | features |
|---|---|
| margin | detector margin X - tau |
| share | sample share |
| belief | margin, share (same form as the current S-bel: isolates the LABEL) |
| +cap | belief, word log-probability, visual gain, entropy |
| +att | belief, region margin R - tau, Look excess mass, top-1 attention weight, Look box area |
| +vqa | belief, VQA P(yes) |
| all | everything |

**Questions and how each is answered** (5 image folds, out of fold; image bootstrap 95%)
1. Signals: single-signal AUROC for wrong vs right, split into RIGHT (unnamed-present vs unnamed-absent) and MENTION (named vs unnamed, both
   present), compared with the order on the proxy. Label ablation: the same features on the same images fitted to `named` instead of `right`.
   The current Flickr8k-fitted gates (arbiter, belief) are applied unchanged as a third row.
2. Transfer: leave-class-out folds (every class scored by a model that never saw it) against image folds. Flickr8k: the fitted gate on the blind
   visual audit in explore/ceilings (one judge, Claude, not human), description only. The 89 or so classes without labels use the
   same coefficients (no class identity is a feature); if leave-class-out U is <= 0, unlabelled classes additionally need S4's contradiction.
3. Errors S4 keeps: the same AUROCs, and the number wrong/right among flagged, only on claims whose margin is >= 0.
4. Promise: conformal risk control (Angelopoulos et al., arXiv 2208.02814). Fit on shards 0-1, choose the threshold on shard 2 so
   that expected right objects flagged <= alpha x expected right objects, alpha = 2% and 5%; at most 3 flags per caption. It covers labelled COCO
   classes, images like Karpathy val, and FLAGS, not the wording that the deletion step then produces.

**Choice for dev.** Out-of-fold U = 100 (wrong flagged - right flagged) / images. Among the models, the one with fewest features whose U is within one
bootstrap standard error of the best. That one gate, fitted on all of cocofit at 0.5, is `S-human`. No second attempt on dev.

**We give up if**
- fewer than 100 wrong labelled claims in cocofit: only margin, share and belief are fitted and no feature ranking is claimed;
- the chosen gate's out-of-fold U is <= 0, or is not above the current S-bel and S-s4 on the same claims: no dev run, report the negative;
- refitting to human labels gives the same decisions as the proxy fit (U difference interval includes 0): report that the label did not matter;
- on dev, S-human does not beat both its `@rand` twin and the best Flickr8k-fitted LCR-S gate: the route stops (ROTALAR, 24 December).

**Smaller sample.** Shards are fixed random subsets. With 2 shards everything runs except that the conformal step uses shard 1 for calibration.

**Amendment (2026-12-23, before any cocofit or dev output; found by the synthetic test).** RIGHT is a biased contrast: present-but-unnamed claims
are selected for low salience, absent ones are not, so a pure salience signal scores BELOW 0.5 on it (0.25 in the simulation). Whether a signal
helps is therefore read from `all` (right vs wrong over all claims) and from U; RIGHT and MENTION are descriptive only.

---
