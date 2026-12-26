# Fourth red-team review: the retelling step (2026-12-24)

Scope: only "Yeniden anlatma" and its wiring. CPU only, no model was run, no test split was opened, no other project file was changed. My code (own claim list, gate refit, cascade, retelling rule, U, law
constants, tally) is in the session scratchpad `review4/{r1,dev,law,judge,j2,margin,m2,rand}.py`. Reused from the project: `lcr.claims`, `lcr.chair` (word lists), `coco_object`, `final.systems` (only for the @rand simulation) and the stored rewrites, draws and signals.
"Judge" = the blind AI judge. U = 100 x ((wrong - right removed) - (wrong - right added)) / images.

**Verdict.** Every number I was asked to check reproduces. I found no label leak that matters and nothing that must crash the test run. One real defect (A): retelling feeds the gate the wrong margin. It is the same in evaluation and test code, and correcting it approximately changes no
final dev caption. The other findings concern one control row (C), silent fallbacks (D) and what may be claimed (B, E).

## 1. Confirmed numbers

| dev U | beam | GIT | n1 | n2 |
|---|---|---|---|---|
| old primary -> cascade | 0.75 -> 0.95 | 1.65 -> 1.70 | 2.10 -> 2.00 | 4.50 -> 4.95 |
| doubted (wrong) | 29 (20) | 53 (35) | 55 (39) | 90 (74) |

- Cascade - primary, four drafts, bootstrap by image: dev +0.15 [-0.10, 0.45]; cocofit +0.31 [0.07, 0.56].
- My rebuilt final captions equal the stored ones on 226 of 227 (dev) and 277 of 278 (cocofit). The dev miss is only "sweat - shirt" against "sweatshirt"; I did not inspect the cocofit one.
- `retell_law_dev.json` (written with the evaluation) equals my own retelling rule on 227 of 227. `test_retell.py` and `test_retell_again.py` pass (15 tests).
- Judge: absent 147 / 60 / 45 / 55 (draft, primary, cascade, A+B); cascade against draft 141 / 15 / 71; stuck captions 24 / 4 / 15 of 43, absent 18 -> 3. No pair of identical captions has different labels; the two label files do not overlap and merge exactly.
- Law: a = 1.4000 (215 wrong), b = 0.7619 (63 right). My refit of `gate_clean` gives the same weights. Label-free dev predictions 1.08 / 2.21 / 2.56 / 4.33.

## 2. Findings, by severity

**A. The beliefs of the retelling step use a different margin from the one the gate was fitted on. Verified. Affects evaluation and test equally.**
`gate_clean` is fitted on `s_image_veto - tau` (`explore/evidence/human_gate.py:29`: best rival-aware score over the whole image). The pool claims carry `s_claim - tau` (`explore/learned/claim_features.py:101`, `scalars[0]`: score in Look's regions only). Both `explore/combined/retell.py:58,85` and
`explore/learned/retell_again.py:46,64` pass this to the gate as "margin". For the same beam-draft claim the two differ in 25-30% of cases, always downwards, by 0.35-0.41 logits on average.
*Scenario:* an object clearly visible elsewhere in the image gets P < 0.5, and every caption naming it is excluded, although the gate itself would trust it.
*Size:* with the stored image-level margin (`scalars[8]`; close to the gate's, but without the rival rule) 97 of 687 dev beliefs and 124 of 784 cocofit beliefs rise above 0.5; none falls. The final caption changes for **0 of 43** stuck dev images and 4 of 55 on cocofit (summed U 28 -> 30). `@retell` changes in 4 of 227 (dev).
I did not measure `@retell_ev` and `@tlc`; A+B uses the size of P, so it is more exposed.
*Fix:* either store `rec["s_image_veto"] - rec["tau_claim"]`, re-extract and repeat the cocofit reading before the freeze, or keep the code and write "belief = the gate's formula applied to Look's region score". Do not write that Check's gate probability is averaged. The first option changes a frozen-to-be system for almost no gain.

**B. "The caption Check believes" is not shown to matter; avoiding the doubted word is enough. Verified.** Compare with the `likely` arm (most probable own caption without the doubted words):

| stuck images | same caption | summed U: cascade step | likely | random own caption (expected) |
|---|---|---|---|---|
| dev, 43 | 40 | +12 | +9 | +2.3 |
| cocofit, 55 | 48 | +28 | +33 | +23.7 |

So the last step is supported as "say it again without the doubted word"; the beliefs about the *other* objects have no measurable effect. `final.py` has no row for this. *Fix:* word the claim this way, or add an `@likely` row before the freeze (the pool is already made).

**C. `@rand` is no longer comparable, and the protocol describes it wrongly. Verified on dev beam.** `final.py:75` takes the number of random edits from the three-step system, but random claims normally have no retelling text. Edits: 29 instead of 14; U(@rand) -0.60 instead of -0.30. The extra negative edits widen "LCR minus @rand" although the
random twin does not have the step that produced them. Also, line 81 uses all three STEPS, so a random claim that happens to be doubted *is* retold (1 of 29 here); the protocol (16:56) says `@rand` uses only the first two steps.
*Fix:* build the twin from `@noretell` (`changed` from `STEPS[:2]`, cascade with `STEPS[:2]`) and compare it with `@noretell`; or leave it and state this limit.

**D. Missing texts fall back silently. Verified in code; I found no path in the planned test run that triggers it.** `check_told` (`final.py:122`) tests only that the file exists. `cascade` reads with `.get`, `final.py:85` uses `.get(tag) or drafts`, and `law.py:136` uses `again.get(...)`. A claim without a text looks the same as "no caption found" ("").
- *Scenario that exists now:* the local `out/zoomed_cocodev{0,1}.json` have an old format without `re_look` and `cut`. `zoomed.py:37` skips existing files. If they are copied to a rehearsal machine, nothing raises: `LCR` becomes retelling only (I reproduced this: `@noretell` changes 0 captions).
- For the test there are no such files locally. `retell.doubted` covers both gates and `@lp`, and its keys come from the claims already in `zoomed`, so `texts.setdefault` creates no incomplete entry and the gate's claims do not change.
*Fix:* in `systems()` and `law.report`, assert that every chosen claim has the keys `re_look`, `cut` and `retell`.

**E. The evidence for the step is the judge, not U. Verified; mostly disclosed.**
- Dev U: the interval includes 0, n1 is exactly on the allowed limit (-0.10), and the removal part is -0.06. The gain is therefore from added right objects, the reason given for rejecting A+B. The cascade rule had no removal condition, so no rule was broken, but the report should say so.
- The step was designed from the cocofit "stuck" table, so its cocofit interval [0.07, 0.56] is not independent. The protocol never states this number, although it was an adoption condition: it is only in `retell_again_fit_gate.json`. Add it.
- The "rastgele örnek" row in the 16:45 table (0.53 / 2.37 / 3.80) differs from the stored file (0.47 / 2.60 / 3.63), which was rewritten at 16:55. Update the table.
- The 227 judged captions come from 179 images and the 43 stuck ones from 32. Clustered by image: cascade - primary +0.18 [0.08, 0.30]; A+B - cascade +0.10 [-0.09, 0.30]. Same decisions.

**F. The judge could partly guess the system. Verified as possible, not as having happened.** Four captions are shown together. In 155 of 227 items exactly one caption is printed twice and it is always primary = cascade; only in 9 is the single repeated caption the draft. A judge that notices "the repeated one is the system" could favour it. Letters are shuffled and
the instructions do not mention it. The sheets are dated 16:49:49 and the label files 16:51:38 and 16:51:49, so about 114 items per judge took under two minutes: quick judgements. I judged two sheets (8 items) before opening the labels and would dispute at most #179. *Fix for later rounds:* print each distinct caption once.

**G. `newcap.py`: the prediction is label-free and the criteria match, with small gaps. Verified by reading.** `predict` uses only P, a, b and the image count. (Labels are computed inside `law.doubts` during `write`, but are neither used nor stored.) Coverage, MAE < half the constant's, and sign are as in the protocol; the sign test is slightly stricter (it also requires U <= 0 when the prediction is <= 0).
- `score` accepts fewer than three models: if one download fails, two covered models can print `holds: True`. `run_newcap.sh` continues after a failure. *Fix:* assert three models in `predict` and `score`.
- `score` re-reads the edits and `law_parameters.json`; if either changed after `predict`, the interval uses other values than the filed prediction. *Fix:* recompute the prediction and assert equality.
- It reads `A_cocodev*_lcr4_cons.json` without checking for 50 draws; the local copies have 10. *Fix:* call `final.check_draws`.
- *Suspected, from memory, not checked:* `nlpconnect/vit-gpt2-image-captioning` was trained on COCO 2017 train, which contains most of val2014 and so probably these images. Its drafts may be unusually correct here; "new model" would hold, "unseen images" would not. Check the model card.

**H. Minor.**
- For cocofit n1/n2 drafts the doubt uses `gate_clean`, fitted on beam labels of the same images (`law.py:39`), so P has seen related labels. Effect: the doubted sets differ from out-of-fold ones by 4 (n1) and 3 (n2) entries. Beam doubts and all beliefs are out of fold. Say "not out of fold" for n1/n2.
- `run_final2.sh:23` checks `cons` and `zoomed` but not `retell_<split>.json` before the `law` part; a missing file stops the run only at scoring (loud, resumable).
- `retell_again.py:51-58`: once `scores.npz` arrives, the "gate" mode also averages in the rewrite candidates, so its results change. On dev the assertion stops it; on cocofit it overwrites the file.

## 3. Checked, nothing found
- **Dev labels:** not used to fit or choose the step; the candidate and its conditions were written before the dev reading (by protocol order and file times; the work is uncommitted, so git cannot confirm it). All arms were printed on dev, which the protocol discloses.
- **Same rule in both codes:** pool, word forced to P = 0, objects without a belief pass freely, ties, normalisation, share dictionaries (all classes in the 50 draws, absent = 0). On stuck dev images no wrong object without a belief was added. The final cascade also requires the doubted class to be gone; this changes no dev caption.
- **GIT and Flickr8k ids:** `test-git` reads our own draft and shares from `A_test`, which `run_final2.sh:20` requires; ids such as `test_0001` get a hashed seed.
- **Order in `run_final2.sh`:** edits, naming, retelling, score is correct; all frozen-file patterns resolve (79 files), and the project modules `retell.py` imports are among them. The three shell scripts parse.
- **Decision rules:** cascade added, A+B not primary, threshold 0.5 kept, off-list closed: each follows the condition written before it. I did not recompute the last two.

**Before the freeze:** decide A (keep and reword, or fix and repeat), fix C, add the assertions of D. The rest is wording.
