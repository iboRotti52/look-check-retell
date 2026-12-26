# Red-team review (2026-12-23, late evening)

Independent reviewer. CPU only, no network was run, no COCO dev/test output and no validation/test reference was read to choose anything.
Scripts `c1`..`c7` in this folder reproduce every number marked [cN]; other numbers name their file. "Proxy" = reference mention. "AI judge" is not human.

## 0. Act on these tonight
1. **The "false evidence" test is broken for S4** (section 3, F1). The queued CEM runs will be judged with it.
2. **Trained checkpoints are not in any archive.** `colab/run_retell_s4.sh` and `run_retell_cem.sh` tar results, logs and outputs, never
   `data/cache/ckpt/retell_*.pt`; `colab/run_final.sh:11` refuses to run without them. The VM was already lost once today. Without the
   checkpoints F1 cannot be repaired after the fact either.
3. **The selection script lets systems through without their control** (F2). Fix before the dev table is read.

## 1. The contribution and the story
**Contribution (two sentences).** Verify-then-edit helps a captioner only where the share of wrong words times the verifier's hit rate exceeds the share of
right words times its false-alarm rate, and in a fine-tuned captioner wrong words are rare enough that this is a tight condition. We measure that
condition for a class-calibrated detector and the captioner's own confidence with human object labels, and give an editor that acts only when P(word is right) < 0.5.

This is defensible because it survives either outcome of dev. "We propose four Retell variants" does not: none has a supported win.

**Evidence needed by 26 December**
- a gate fitted on `cocofit` (human labels), with a hits-against-harm curve for detector only, captioner only and both, at the SAME number of edits;
- the same edit policy on drafts with different error rates (section 4, action 3), with the break-even point marked;
- one frozen test run on 5,000 COCO images: wrong and right objects removed and added, CIDEr;
- a correct intervention test for the trained pathway (F1).

**Four results to tell**
1. Look: attention becomes a usable pointer once its shared background is removed (12.9% to 80.4%, `report/final/generated/settled.tex`; not recomputed here).
2. Proxy labels mislead: the AI judge calls 15% of proxy-wrong claims wrong and 0 of 42 proxy-right ones [c6]; S4 looks good on synthetic swaps and
   weaker on real drafts (human pilot below).
3. The break-even / matched-budget figure on COCO human labels.
4. Final test table: draft, always-act-on-Check, calibrated gate, captioner-only gate, random.

Human pilot arithmetic (`report/progress1_pilot/pilot/pilot_partial.json`, one annotator): S4's contradictions hit a wrong word in 7/13 + 21/48 = 28/61 (46%, Wilson
[34, 58]). Acting on all of them is not shown to pay. Without the 15 stuff cases (0 correct) it is 28/46 (61%, [46, 74]). So "leave stuff alone" is supported, and little else.

## 2. Design from first principles
**Look does no work in the correction (confirmed).** Look's region score is a maximum over a subset of the boxes, so R_c <= X_c and "contradicted" reduces to
X_c < tau_c. On all 4,530 non-skipped claims the two agree with 0 exceptions [c3]. Look only separates keep from keep-elsewhere (both leave the word) and replace from
remove (LCR-S treats both as a cut). In every deletion-only `S-*` system (all but `S-arb+rep`, which writes the substitute read from Look's box), the choice of box cannot change a caption. The title promises otherwise. Either the
substitute route earns Look a role (U-full against U-img in `explore/utility/PLAN.md` is the right test) or the paper says plainly: Look explains and displays.

**The threshold optimises the wrong population.** tau_c separates "mentioned twice" from "random image that does not mention c". In use Check meets words the captioner
chose to say. 68.5% of the random negatives fall below tau, but only 13.6% of claimed-but-unsupported thing words [c4]. Part of the gap is that most of the latter are
really present, which is the same lesson: this label cannot set the threshold.

**Lambda contradicts the utility.** Maximising F_u - lambda F_p is the best 1:1 trade only when lambda = P(right)/P(wrong). The pilot's 3/37 gives 11.3 (wide interval), the proxy
gives 3.2; S4 uses 2.5 [c6]. S4 acts too readily by the project's own U. A logistic P(right) with one 0.5 cut replaces lambda, tau, the arbiter and the belief gates.

**The rival term helps the test it was built from, not real drafts.** On clean swaps it adds about 18 points, but those swaps are drawn from the very sets the term uses. On
real thing claims it LOWERS the margin's AUROC against the proxy: 0.684 with, 0.709 without, difference -0.025 [-0.036, -0.013] [c4]. Weak label, but no real-draft
evidence supports the term. Re-test on `cocofit` and drop it if it does not help there.

**Vocabulary and COCO.** Only 274 of 665 editable thing claims on B_cal, and 12 of 37 flagged ones, are COCO-80 objects [c3]. Most clothing is invisible to U: deleting a real shirt
costs nothing. Edits on classes COCO cannot judge should be OFF in the main system, not guarded by a second rule.

| part | verdict |
|---|---|
| sink correction, frozen heads | keep, as the Look result |
| SAM for persons | remove from the method; persons are never checked or edited. One line in the text |
| five actions | merge: keep / substitute / cut |
| rival term, lambda, tau, arbiter, belief, share | replace by one calibrated P(right); keep the detector margin as a feature |
| stuff | not editable; report why (0/13 human-judged removals right) |
| LCR-G, A, A+, no-recheck, B1 | one line each at most: "ban and rewrite introduces new wrong objects" |
| LCR-T | **keep even if it lost**: it is the proposal's method, and an honest intervention test of it is a result |
| CEM | keep one run, only with a repaired test; drop kappa=1, withdraw-only and patch-dropout rows |
| LCR-S | keep as the single executor |
| RUOR, repaired/lost/net on Flickr8k | remove from the main table; one sentence as the misleading proxy |

## 3. Errors
### Confirmed
**F1. The S4 "false evidence" condition barely changes the evidence.** `lcr/evidence.py:150-151` recurses into a record's regions, but line 146 changes only regions whose own verdict is
"contradicted". For S4 the region verdict comes from `decide(..., tc=-inf)` (`lcr/region_evidence.py:354, 369`), which can never return "contradicted". The pathway reads the region tokens
(`evidence.py:74`), so their alternative stays true. On B_cal [c1]: region alternatives changed 0 of 142; `remove` claims whose tokens change 0 of 34; `replace` 15 of 16 (only the substitute
field); images with any change **14 of 635**.
- Consequence: "masked 22.0%, false 0.0%" for LCR-T s4c (protocol, 17:09) compares an intervention on up to 635 images with one on 14. 0 of 14 still allows up to 23% (exact 95%). "S4 evidence content
  is not read" is not established by that row. The tiny gates and unchanged CIDEr still suggest weak use.
- The first run is not affected in this way: those records have no regions and adoption fell from 41.0% to 0 (`results/retell_ours_sink.json`), so its labels were swapped.
- The unit test (`tests/test_unified_lcr.py:93-98`) filters on region verdict == contradicted; on S4 records that filter is empty, so the check would be vacuous.
- `false` never touches kept claims, so it cannot measure what CEM's "withdraw" trains.
- Fix: when the parent is contradicted, change every region's alternative; add two interventions, keep -> consistent remove (`evidence.withdraw`) and remove -> keep; report the change **per touched
  image**, with masked on the same images.

**F2. `scripts/58_select_retell.py:32, 39-40`: no twin means no test.** `S-arb+rep`, B1, LCR-G/A/A+ and the trained systems have no `@rand` entry, so `twin is None` passes them. The protocol says S-arb+rep is
read against S-arb@rand. Synthetic demonstration [c2]: S-arb is rejected by its twin, S-arb+rep with U 0.15 against that twin's 0.50 is chosen; LCR-A+ is eligible while LCR-R has 0.75.
Fix: explicit control map, S-arb+rep -> S-arb@rand, guided -> LCR-R, trained -> own b0plus; missing control = not eligible.

**F3. The random twin is too easy.** (a) `lcr/subtract.py:191-193` excludes the gate's flagged claims, so the twin draws from a cleaner pool than chance: for S-bel 16.2% proxy-wrong against 26.0%
for a true random draw; S-s4 23.2% [c7]. (b) When most claims are right, random deletion has negative U, so any system with U > 0 beats it almost automatically. The demanding control is
**another signal at the same number of edits**. On B_cal (proxy) S4's 37 flags have precision 0.730, and the 37 lowest-log-probability words 0.757 [c7]. The detector is not shown to beat the captioner's own
confidence. (c) LCR-R skips the re-check that LCR-A+ gets and may touch stuff (`lcr/guided.py:91-106`).

**F4. B_cal results use thresholds fitted on B_cal.** Refitting tau on B_fit only [c4]: contradictions 50 -> 58, proxy-right ones among them 17 -> 25, proxy-wrong unchanged at 33; precision 0.660 -> 0.569. Over all B: 0.635 in sample,
0.524 out of fold. Every B_cal row built on S4 (S-s4 lost 2, net +1.41) is optimistic. The arbiter and belief gates are also fitted on in-sample margins (`scripts/53:65-78`, `57:37-51`), so
their margin feature will shift on COCO. The documents admit "not independent" but give no size.

**F5. Table I partly reports its own target.** lambda is picked as the setting whose out-of-fold thing false-alarm rate is at most 3% (`scripts/45:144-146, 198`), and the abstract then reports 3.0% as a result. S2 was not tuned to a matched
rate. On all swaps S4 and S2 are equal (55.5 and 55.9%), and stuff alarms rise from 1.6 to 5.4% (`report/generated/check_s4_macros.tex`). 590 of 834 "clean" swaps are *dog*; without dog the catch rate is 62.3%, not 80.8% [c4].
Remove the number from the abstract; show the non-dog value.

**F6. COCO dev is too small to rank these systems.** CHAIR can see only 4 of S-s4's 17 edits on B_cal and 12 of S-bel's 74 [c3]. If that rate held, S-s4 would have about 13 visible edits in 2,000 images and U a 95%
half-width near 0.35 [c7]. Differences between S-s4, S-arb and S-s4bel will be noise. COCO drafts may contain more errors, so check the count first. Pre-declare two or three candidates and pool out-of-fold
`cocofit` with dev for description.

### Checked and found sound
- CHAIR (`lcr/chair.py`): truth is the union of instances and references, mentions are counted with repeats, documented differences are harmless. List quirks are the authors' ("orange shirt" -> orange, "dirt bike" -> bicycle, "bat" and
  "racquet" unmatched [c5]); state that a substitute "bat" or "racket" may be invisible. This was a reading plus 16 probes, not a run of the original code.
- CIDEr: non-PTB tokens applied equally to all systems; valid for differences, not against published tables. Bootstrap units are images and paired.
- Bundle thresholds and all 4,594 recorded decisions reproduce exactly [c4]. Selection is separated from COCO test, with a lock.
- B0's epoch was chosen on validation: CIDEr 0.979 / 0.974 / 0.968, but RUOR 15.8 / 14.1 / 14.5 (`results/finetune_A.json`). It changes no comparison between systems that share B0. Disclosed already.
- Re-check circularity (`guided.accept`): the same detector proposes and approves, and cannot see out-of-vocabulary words. Known; CHAIR breaks the circle, so do not cite acceptance as accuracy.

### Suspected, not demonstrated
- S4 may gain from OWLv2's LVIS training on COCO images; the script's subgroup tables should be shown, not only stored.
- CEM's real branch drops evidence tokens (`p_drop`) and its counterfactual branch does not (`scripts/06:237-247`); if all of a claim's tokens are dropped the margin compares nothing with a withdrawal. Probably rare.
- The AI judge saw some B_cal images earlier and is the same model family that built the system. Use fresh images and a new session.
- "at the camera" references still count as positives for tau (documented in `docs/CHECK_S4.md`).

## 4. Next 60 hours, by value per effort
1. **Repair and protect (under 1 h of coding, no extra GPU).** F1 fix with keep/remove flips, F2 control map, checkpoints into the archives. Then re-run only the evaluation of LCR-T and one CEM model.
2. **One gate, human labels, matched budgets.** Fit P(right) on `cocofit`: detector, captioner, both, both without the rival term. Figure: wrong against right words flagged. This also answers "does Check add
   anything?", the question the paper stands on. Mostly CPU once the records exist.
3. **New: break-even experiment.** The same frozen Look, Check, gate and cut on drafts with different error rates: B0's beam caption and B0 nucleus samples at two temperatures, on the same COCO dev images. Human
   object labels already exist, wrong words become more frequent, and F6's power problem shrinks. Plot U against the draft's error rate, with the predicted crossing pi*TPR = (1-pi)*FPR. Decoder sampling plus
   records on cached features, no training. Fix temperatures and the prediction in writing first. I searched docs/ and explore/ and found no such plan. (Samples also raise fluency errors: report CIDEr per source.)
4. **Freeze by 26 December morning with at most three candidates, then run the test once.** Fresh-session AI judge on unseen images for the winner, labelled as AI.
5. **Rewrite the paper around section 1 and record the demo** with one success and one harmful edit. The team must confirm the contributions text.

**Stop:** the learned editor route; CEM ablations and patch dropout; second seeds of losing systems; new LCR letters; zoom unless its pilot passes on 24 December; more S4 threshold work on Flickr8k; Flickr8k proxy net tables; LCR-A+.

## 5. Five-page outline
| part | length | content |
|---|---|---|
| Introduction | 0.5 | the frisbee example, why correction can hurt, contribution, three questions |
| Related work | 0.4 | half of now: CHAIR, detector-based correction, decoding-time verification, trust in evidence |
| Approach | 1.2 | **Fig. 1** simplified: draft -> Look -> Check -> gate -> keep / substitute / cut, with LCR-T as a dashed alternative. Equations: Look, detector margin, P(right), decision rule and break-even. Pathway in one paragraph |
| Results | 2.0 | **Fig. 2** two panels: Look accuracy steps; one raw/corrected attention pair. **Fig. 3** two panels: matched-budget curve; U against draft error rate. **Table I** COCO test. **Table II** ablations plus the repaired intervention test, touched images only. **Fig. 4** one success, one failure with images |
| Conclusion, limits | 0.3 | |
| Appendix, references | 0.6 | contributions, short bibliography |

Goes: Table I (Check versions) becomes two sentences; the pilot table becomes one sentence; the 14-column Retell table, net-repair figure, 10-row ablation table and text-only example table go. "Q1-Q5" becomes three questions:
does Look find the region, when is a doubt worth acting on, does the repaired caption improve under human labels.

**Abstract**
> Captioning models sometimes name objects that are not in the image. Look-Check-Retell reads the captioner's own attention to find the region behind each object word, asks a separate detector whether the object is there, and edits the
> caption. Removing the background that all words share raises region accuracy from 12.9% to 80.4% on Flickr8k. Correction is harder, because most words are already right: an edit pays only if the doubted word is more likely wrong than
> right. We therefore calibrate this probability on COCO object labels made by people and edit only below one half. On 5,000 held-out COCO images the editor removes [RESULT] wrong and [RESULT] correct objects, against [RESULT] and
> [RESULT] for the same number of edits chosen from the captioner's confidence alone; CIDEr changes by [RESULT]. Across drafts with different error rates, editing starts to help at about [RESULT]% wrong words. A trained evidence pathway
> changed [RESULT]% of the captions whose evidence we reversed. [One sentence: what this says about when to verify.]
