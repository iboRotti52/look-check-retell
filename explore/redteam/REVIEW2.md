# Second red-team review (2026-12-24)

CPU only. Scripts `d1`..`d7` in this folder; a tag such as [d1] names the script behind a number. COCO dev and cocofit were read. No test reference, label or
output was opened. "Judge" = the blind AI judge, not a human. Counts are written wrong/right.

## 1. Most serious
**A. The VQA witness was trained on the evaluation images, and nothing says so. Confirmed.** The gate's third feature is `Salesforce/blip-vqa-base` (`scripts/31:66`). BLIP's `configs/vqa.yaml` trains on
`vqa_train, vqa_val, vg_qa`, and the BLIP paper says it uses both VQA2.0 training and validation splits. VQA2.0 validation images are COCO val2014, the source of cocofit, dev and all 5,000 test
images. The model therefore saw human questions and answers about these very pictures. `scripts/55:24-39` discusses BLIP captioning and OWLv2 but not VQA.
How much it inflates results cannot be measured on COCO. What the witness contributes can be [d3]:

| final system, gate refitted on cocofit | BLIP dev U | GIT U |
|---|---|---|
| frozen gate (detector, sample share, VQA) | +0.50 [0.00, 1.00] | +1.40 [0.60, 2.20] |
| without VQA | +0.45 [-0.10, 0.95] | +0.70 [-0.05, 1.50] |
| frozen minus without VQA | +0.05 [-0.40, 0.55] | **+0.70 [0.15, 1.30]** |

Half of the GIT gain needs the exposed model, and without it neither interval excludes zero. **Do:** add an `LCR-noVQA` row to the test. It needs no GPU, because `zoomed.py` writes texts for every eligible claim. Freeze its
weights now. Disclose the exposure.

**B. The reported dev result is not the frozen system's. Confirmed.** `dev.py` uses `apply`; the test uses `cascade` with the degeneration filter. Protocol: 33 changed, 26/12 out, U +0.70 [0.20, 1.30], CHAIR_i -0.83. The frozen
system on the same data: **28 changed, 22/12 out, U +0.50 [0.00, 1.00], CHAIR_i -0.66 [-0.98, -0.36]** [d6]. The filter stops five rewrites and all five had been scored as wins, among them "a man is holding a bunch of white fluffy fluffy
fluffy..." and "a closeup of a bent up of a bent up of...". U rewards broken sentences. Report the frozen number. GIT was already run with the filter. The BLIP judge round (65 -> 13) also judged unfiltered output.

**C. The GIT effect depends on COCO's missing labels.** LCR removed 39 objects COCO calls wrong; the judge marked that word in only 18 [d7].

| U, LCR against draft | GIT | BLIP dev (unfiltered) |
|---|---|---|
| COCO labels | +1.40 [0.65, 2.30] | +0.70 [0.20, 1.25] |
| no credit for a removal the judge did not mark | +0.35 [-0.30, 1.10] | +0.55 [0.05, 1.05] |
| such a removal counted as a correct word lost | **-0.70 [-1.50, 0.10]** | +0.40 [-0.10, 0.95] |

Truth lies between the rows if the judge is right; it was unsure on some items and may miss words (11 of the 21 unmarked removals were on drafts it was sure about). BLIP drafts are the sturdier evidence (23 of 26 marked), GIT is not.

**D. Training has no shown benefit in U.** Same gate, same filter, BLIP dev [d7]: untrained rewrite `re_look` +0.60 [0.15, 1.10] with 12/2 out; LCR +0.50 with 22/12 out; difference -0.10 [-0.60, 0.40]. On cocofit it is +1.07 against +1.00. LCR also does not beat CEM+
without evidence (+0.10 [-0.40, 0.60]). "Trained Retell beats cutting (+1.00 on GIT)" is correct arithmetic, but cutting is possible on only 18 of the 52 images; the gain is mostly **reach**, and an untrained rewriter has reach too. `final.py` has no such row.

## 2. Recomputation [d1, d2, d4]
Own CHAIR matcher, own bootstrap. Everything reproduces except B.
- dev and GIT: all changed / removed / added counts and U values match. My matcher gives slightly higher absolute CHAIR_i (4.18 against 4.15; GIT 3.49 against 3.45), equal differences.
- Break-even: all U values match. Beam S-s4 minus S-lp is +0.30 [-0.05, 0.65] here against [0.00, 0.65]: do not call it significant.
- Executor race: all rows match. plus_look - cut +0.63 [0.17, 1.13]; plus_look - elsewhere +0.27 [0.07, 0.50].
- Interventions: CEM and the three CEM+ seeds match (keep -> remove -71.5, -70.6, -70.6, -71.0).
- Judge: 65 -> 13 and 25 -> 9 match, as do better/worse counts (48/16, 29/11) and 14 of 70, 20 of 38.
- Missing from the text: the judge data also contain correct nouns GAINED. BLIP: 104 lost, 79 gained; GIT: 54 lost, 37 gained. Net right minus wrong nouns per changed caption: BLIP +0.30 [-0.01, 0.61], GIT -0.02 [-0.46, 0.44].

## 3. Will the test run be right and fair?
**Will fail (confirmed by reading and file listing):** `run_final2.sh validation`. `zoomed.py:39` opens `A_validation_lcr4_capsig.json`; only `A_validation_look4_capsig.json` exists. `final.py:31` knows the alias, `zoomed.py` does not. Copy the file or add the alias.

**Weak points**
- The lock tests only that `retell_frozen.json` exists. Store SHA-256 of `gate.json`, the CEM+ checkpoint, `compare.py`, `final.py`, `zoomed.py`, and compare before scoring.
- No early check for the checkpoint: a missing `retell_ours_cemplus_lcr4_A.pt` stops the run only after features, records, samples and VQA. Test for it in the first lines.
- `final.py:97-98` saves the report before the captions. A crash between them leaves a report that blocks a rerun and no captions. Save captions first.
- `scripts/32` seeds by position in the remaining list, so an interrupted run draws different samples (the gate's `share`). If it is interrupted, delete the partial file and restart that shard.
- `--dry` on BLIP dev is not a full rehearsal: those `zoomed` files predate the stored cut.

**Fair:** @ctrl, @lp and @rand use the same steps, filter and fallback. Eligibility uses only the COCO word list; no label is read before scoring. @cut has the same doubts but far fewer edits, so describe it as such. @rand matches changed captions, @lp matches doubts.

**The filter** also rejects harmless repeats ("a blue and white ... a blue and white patterned ceiling" on dev). Leave it: changing it now would be tuning.

**Power, if dev's +0.50 is true:** standard error about 0.16 at 5,000 images, so the primary U test succeeds with probability near 0.87. The Look claim is weak: +0.27 (cocofit), -0.10 (BLIP dev, frozen system), +0.25 (GIT). Expect it to stay unresolved and write that sentence in advance.

## 4. Leakage and circularity
- cocofit and dev share no COCO image id [d1]. The out-of-fold scheme groups by image and is sound; `gate.json` refits exactly [d3].
- Gate choice: best of several models on the same out-of-fold claims, so its +1.00 is optimistic. The dev numbers are not affected.
- **plus_look by the tie rule:** disclosed, but the rule did not list this arm, and the tie-break order was argued from dev (direction U). `re_look` had the larger U on cocofit and also on dev. Call plus_look "chosen for coverage, not for U".
- OWLv2 and LVIS: no sign that the gain lives on images LVIS may have trained on. GIT U is +1.96 [0.44, 3.70] on the 459 LVIS-validation images, +1.23 [0.32, 2.21] elsewhere; BLIP +0.65 and +0.71 [d1]. The first group is small.
- GIT: the model card says pre-trained on 10M pairs and fine-tuned on COCO, without naming the split. *Suspected:* Karpathy train. If it saw these images, its drafts are better than in real use, not worse. Say the split is not documented.
- GIT is "another captioner" but not independent data: same 2,000 images, and `share` comes from our own BLIP samples.

## 5. What can be said about size
- **Without "dining table"** (removed from drafts, outputs and truth): GIT U +1.15 [0.45, 1.85], CHAIR_i 2.80 -> 1.88; LCR minus cut +0.85 [0.30, 1.45]; BLIP U +0.75 [0.25, 1.30] [d1]. Tables alone do not explain the gain.
- **LVIS cannot settle it.** LVIS states absence only for a few classes per image. Of 22 COCO-wrong GIT mentions on LVIS images, 16 are undecided, 5 verified absent, 1 present; for BLIP 60 of 66 are undecided, 3 absent, 3 present. Of GIT objects LCR removed, 4 are verified absent, 0 present, 8 undecided [d5]. Encouraging, far too few.
- **Honest sentence:** "By COCO labels LCR removes more wrong than right objects. A blind AI judge confirms the direction but only 18 of 39 removals on GIT drafts, so the relative drop in CHAIR_i is an upper estimate and the net gain on GIT is not established."
- Drop "-34%" from abstract and video. If one relative number is needed, use the BLIP test result with the judge's count beside it.
- "Retell obeys Check" is supported for words (three seeds). "Retell writes better captions because it was trained" is not.

## 6. One more experiment, and what to leave out
**Experiment: Flickr8k test with B0 and GIT drafts, frozen gate, the no-VQA gate and `re_look`, judged blind.** Flickr8k images are not part of VQA2.0, so this is the only planned data free of problem A, and the judge does not depend on COCO's missing labels. Run after the freeze; it changes nothing in the system. GIT drafts supply
more errors. The 2,000-image GIT dev run took about 18 minutes by the protocol's timestamps (03:43 to 04:01), so 1,000 images with the extra arm should fit in two GPU hours (estimate, not measured). Judge every changed caption in a new session, and ask separately "is this exact doubted word wrong?", which section 1C lacked. Limit: BLIP's decoder was tuned on Flickr8k training images,
the judge is AI, and the count may be small; report it as such.

If a second, smaller job fits: `re_look` on COCO test, to answer D with 5,000 images. Declare it before the freeze.

**Leave out:** LCR2 and LCR+koru; second look and OWLv2-large (one sentence); LCR-G/A/A+; Flickr8k proxy tables; the pooled-gate rows; any claim that Look's location improves correction unless the test shows it; GIT CHAIR_i as a headline.

## 7. Before freezing, in order
1. Put `LCR-noVQA` (weights stored now) and, if affordable, `re_look` into `final.py`.
2. Fix the validation alias, checkpoint check, hashes and save order.
3. Correct the dev row to the frozen system's number in the protocol and report.
4. Write the VQA disclosure and the size sentence.
5. Freeze. Run COCO test once.
