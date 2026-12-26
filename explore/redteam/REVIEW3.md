# Third red-team review (2026-12-24)

CPU only. No test caption, label or outcome was opened; the lock was not touched; no project file was changed except this one. "Judge" = the blind AI judge, not a human.
Counts are wrong/right. U = 100 x ((wrong - right removed) - (wrong - right added)) / images. My code (own object matcher, gate refit, cascade, bootstrap) is in the session
scratchpad `review3/e1..e8.py`; only `lcr.claims.extract` and the stored captions, signals and labels were reused.

**Verdict.** The numbers are right and I found nothing that would make the test score wrong. Two things should be fixed before the freeze (A, B), both small. The larger risk is wording (C to F).

## 1. Findings, by severity

**A. The freeze does not cover the system. Fix before freezing. Confirmed.** `FROZEN` (`final.py:64`) hashes nine files. Missing:
- `final.py` itself, which defines the systems, the primary row and the scoring;
- what decides which claims are doubted: `explore/combined/dev.py`, `explore/evidence/human_gate.py`, `lcr/{trust,claims,vocab,chair,config,coco,pipeline,look_v4,region_evidence,check,captioner,retell}.py`, `results/lcr_check4_bundle.json`,
  `data/cache/owl/class_queries_single.npy`;
- what writes the text: `data/cache/ckpt/decoder_A.pt` (**the primary's only text model**) and `explore/zoom/zoom.py` (crop and encoder);
- the inputs and scorer: `scripts/{02,06,21,32,53,55}*.py`, `explore/evidence/t4_vqa_witness.py`, `explore/external/drafts.py`, `explore/combined/final_gate.py` (used by `ladder.py`), `data/coco/{karpathy_test.json,chair_synonyms.txt}`, `colab/run_final2.sh`, `colab/run_coco.sh`.

The hash list was written for the CEM+ system: it protects the CEM+ checkpoint, which the primary no longer uses, and not `decoder_A.pt`, which it does.
*Fix:* hash all of `lcr/*.py` plus the files above. No script writes `retell_frozen.json`; add a small `freeze` command that stores `sha256`, a one-paragraph recipe, the primary row name and the date, then rebuild `final_job.tgz`
(today's package has no freeze file, as expected; its other files are identical to the repo). Commit first: most of the method is untracked in git, so today there is no public record of what was frozen.

**B. A failure after the COCO score blocks the rest and the archive. Fix before freezing. Confirmed by rehearsal.** The last lines of `run_final2.sh` run `final.py`, then `ladder.py`, then `tar`. If `ladder.py` or `tar` fails, a rerun stops at
`final.py` ("this data was already read once", non-zero exit under `set -e`), so neither the ladder nor the archive is ever made. The header says "every part resumes"; this part does not.
*Fix:* skip `final.py` when its result file exists, skip `ladder.py` when `results/lcr_ladder_test.json` exists, and archive before the ladder as well as after. Also archive `explore/combined/out/ladder_test.json` (needed for a blind repair audit).

**C. "Clean" is true for the VQA witness only. Disclose.** `gate_clean.json`'s dominant feature is the OWLv2 margin (weight 1.26 against 1.01). `scripts/55:30-34` already states that OWLv2 was partly fine-tuned on LVIS boxes, that LVIS uses COCO images, and that 3,886 of the
5,000 test images *may* be in LVIS training; 2,138 are in Visual Genome, which BLIP pre-training used. On existing data (primary, real gate):

| BLIP drafts, cocofit + dev | images | U [95%] |
|---|---|---|
| all | 5,000 | +0.84 [0.46, 1.24] |
| LVIS validation (not detector training) | 1,144 | +0.52 [0.00, 1.22] |
| possibly LVIS training | 3,856 | +0.93 [0.49, 1.43] |
| outside Visual Genome | 2,874 | +0.73 [0.21, 1.32] |
| outside VG and in LVIS validation | 669 | +0.30 [-0.30, 1.05] |

The strata are too small to show inflation (CEM+ has the opposite order), but the least exposed one does not exclude zero. `final.py` reports no strata although `scripts/55` says every table is repeated on them.
*Fix:* rename the row "no-VQA gate" in the report, state the LVIS/VG exposure, and declare the two strata now as descriptive rows. They can be computed later from the saved captions.

**D. The new primary contains no trained Retell. State it plainly.** The primary rewriter is the frozen captioner continuing the draft's prefix with Look's crop. It is not told which word is doubted, except that the prefix ends there. When it says the word again, a rule cuts the phrase. So:
- a positive primary result supports "Look + Check + re-captioning", not "evidence-trained Retell improves captions";
- many doubts lead to no edit: 21 of 49 (cocofit), 16 of 31 (BLIP dev), 9 of 46 (GIT) drafts stay unchanged. Of 28 cocofit edits 11 are cuts; dev 3 of 15; GIT 2 of 37;
- "untrained" means "no Retell training"; `decoder_A` was fine-tuned on Flickr8k. Write "frozen captioner".

**E. The advantage over CEM+ comes mostly from added objects.** Pooled over the three sets, with dev/GIT resampled together by image:

| primary minus CEM+, real gate | U | removals only |
|---|---|---|
| all three sets | +0.37 [0.13, 0.61] | +0.14 [-0.04, 0.33] |
| BLIP drafts only (what COCO test uses) | +0.24 [-0.04, 0.54] | +0.02 [-0.20, 0.24] |

CEM+ also has the lower CHAIR_i on all three sets. On BLIP drafts the two are not distinguishable, and on test this difference has power of only about 0.37. The primary's real advantage is keeping information: CEM+ lowers recall (-0.10, -0.09, -0.20 points; intervals exclude
or touch zero), the primary does not (+0.03, +0.06, +0.06; all include zero).

**F. "Repaired" ignores lost true objects.** `ladder.py:56` counts a repair when a wrong object left and no wrong one came. Requiring also that no true object was lost, perfect gate: cocofit **75 against 48** of 91 (not 82), dev 36 against 23 of 59, GIT 54 against 40 of 73. With the real gate: 28/21, 14/13, 24/24.
The finding survives and is smaller. The perfect-gate U gap is +0.56 [0.18, 0.96] on BLIP drafts, +0.41 [0.06, 0.77] over all three; dev alone and GIT alone include zero. The perfect gate uses the labels: a diagnostic, not a system.

**G. The confirmation rule for the primary was easy to pass, and its audit data were already seen.** 114 captions come from 110 images; clustering by image changes nothing important (section 2). The judge is one AI of the developers' model family. When COCO calls the doubted word right, the primary's changed captions are
judged better 5 and worse 11; when COCO calls it wrong, better 45 and worse 7. After repair, 28 of 114 captions still name an absent object. Consistency hint: of 58 images whose object the judge had marked absent, it marked 50 drafts wrong in the later round.
I looked at 8 of the 114 items and would dispute at most one ("pink boat", #68).

**H. Look's place.** `@ctrl` under the new prefix exists for no development set. The nearest proxy (older rewrites, same gate) gives look minus elsewhere +0.34 on 5,000 BLIP images, but that is seen data; power on test is about 0.68 if true and 0.23 if half. There is also no arm without a crop, so
the test can show "Look's crop beats another crop", not "a crop helps". Do not add an arm now; write the sentence that way.

**Minor.** (1) Run `coco` before `test` on the same machine: `SamBoxes` loads local files only (`look_v4.py:92`) and only `scripts/55` downloads SAM. (2) Run `SETUP_ONLY=1 bash colab/run_retell_s4.sh` first; `run_final2.sh` never installs packages for `test` or `git`. (3) `coco_test_*.log` is not archived.
(4) If `zoomed.py` is interrupted, that shard restarts from zero; harmless.

## 2. Recomputed numbers (all protocol values reproduce)

| set (images, wrong claims) | system, real gate | U [95%] | removed | added | removals only | CHAIR_i |
|---|---|---|---|---|---|---|
| cocofit, out of fold (3,000; 91) | **primary** | +0.83 [0.33, 1.37] | 22/7 | 0/10 | +0.50 [0.13, 0.87] | 4.06 -> 3.55 |
| | CEM+ | +0.70 [0.23, 1.20] | 33/16 | 2/6 | +0.57 [0.17, 1.00] | 3.34 |
| BLIP dev (2,000; 59) | **primary** | +0.85 [0.35, 1.45] | 13/2 | 0/6 | +0.55 [0.20, 0.95] | 4.15 -> 3.71 |
| | CEM+ | +0.45 [-0.10, 0.95] | 17/9 | 2/3 | +0.40 [-0.10, 0.90] | 3.66 |
| GIT dev (2,000; 74) | **primary** | +1.40 [0.55, 2.30] | 29/11 | 5/15 | +0.90 [0.30, 1.50] | 3.45 -> 2.68 |
| | CEM+ | +0.70 [-0.05, 1.50] | 29/20 | 2/7 | +0.45 [-0.20, 1.10] | 2.60 |

- The primary's CHAIR_i drop excludes zero on all sets: [-0.75, -0.30], [-0.68, -0.23], [-1.13, -0.44]. Against cutting alone: +0.70, +0.70, +1.05, all above zero.
- `gate_clean.json` refits to 3e-8. Perfect gate, cocofit: primary 48/91, CEM+ 82/91, difference +0.73 [0.23, 1.27]. Match.
- Primary audit, bootstrap clustered by image: absent 57 / 28 / 16; primary minus draft -0.25 [-0.35, -0.17]; better/worse/equal 50/18/46. Match. Repair audit 50/34/15 and claim audit 35-16-8, 23-8-1, 5-13-73 match.
- **Bootstrap units:** image-level intervals within one set are right. dev and GIT are the same 2,000 images, so they are not two confirmations; pool them only by joint resampling. No interval covers judge error.

## 3. Is "frozen captioner against CEM+" a single-variable comparison?
**Yes, now.** In `zoomed.py:59-67` both arms use the same prefix ids, crop, tokens, beam settings, filter and cut; only the evidence differs. All stored CEM+ texts for the 263 matched claims start with the same locked prefix as `matched.py`'s texts (one apparent exception is "t-shirt" tokenisation, in both arms).
Older `zoomed.py` versions in the Colab packages differ only by the added `cut` and `re_*` outputs, so the stored CEM+ texts come from the same prefix and crop code.
`matched.py` encodes the full image afresh and has no pathway installed; `zoomed.py` uses cached half-precision features and an installed, switched-off pathway. I ran both on 20 claims on CPU: **20 of 20 texts identical, and 20 of 20 equal to the stored ones.** Left untested: GPU half precision.
"Single variable" means the evidence pathway as a whole (weights and evidence together).

## 4. Does the test path compute the primary?
**Yes.** `final.py` row `LCR-clean`: `gate_clean.json`, `worst` (one claim per image, P < 0.5), `("re_look", "cut")` through `cascade` with the filter, else the draft. I ran the real `final.py` and `ladder.py` on GIT dev with all outputs in a scratch folder and texts only from a `zoomed`-style file, as on test: U +1.40, 29/11, 5/15,
the same as my own code and the audit. `ladder.py` runs after `final.py` without missing files. File names, order, the partial-sample guard and the test lock are consistent for `coco`, `test` and `git` by reading.
Not verified: a real GPU run on a fresh machine, downloads, the Flickr8k branch end to end, and `re_*` generation inside `zoomed.py` on GPU (its first full run will be the test; a 32-claim `--limit` run on `cocofit0` first would remove that risk; use a scratch copy, because the output file already exists).

## 5. Selection optimism and what to expect
- **Choice of executor: negligible.** Leaving out any one set, the other two still choose the primary (held-out U +0.83, +0.85, +1.40). Resampling images 4,000 times (dev/GIT together) chooses it every time among cut, primary and CEM+; bias of the maximum about 0.00.
- This does not cover the longer path (about ten executors, several gates, repeated readings of dev, rules written after seeing totals). That cannot be computed; shrink for it.
- BLIP drafts pooled: +0.84 [0.46, 1.26], standard error 0.20 at 5,000 images. **Realistic expectation on COCO test: U about +0.6, plausible range +0.2 to +1.0**, about 43 changed captions, CHAIR_i down about 0.4.

| true U | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.84 |
|---|---|---|---|---|---|---|
| power for interval above 0 | 0.32 | 0.52 | 0.71 | 0.85 | 0.94 | 0.99 |

Allowing for uncertainty about the true value (0.6, sd 0.25), success probability is about **0.74**. Secondary tests, at the seen effect / at half of it: Look's place 0.68 / 0.23; primary minus CEM+ 0.37 / 0.13; perfect-gate gap 0.79 / 0.28. Removals only at +0.5: 0.96.

## 6. Wording that can be defended
**If the test passes:** "On 5,000 COCO test images, doubting at most one object per caption and letting the frozen captioner rewrite from that point with a crop of the attended region removed more wrong than right objects by COCO labels (removed a/b, added c/d; U ..., 95% interval ...) and changed about 1% of captions."
Always print removed and added counts and the removals-only value beside U. Call the change in recall "no measurable loss", never "more informative".
**Trained Retell:** "Trained with counterfactual evidence, Retell follows Check's verdict and repairs more wrong words when the verdict is right (diagnostic with label-given doubts). With our real Check, where a quarter to a third of the doubts are false (16 of 49, 7 of 31, 16 of 46 by COCO labels), this obedience also removes correct objects, and the frozen captioner is at least as good."
**Do not write:** "Retell training improves captions"; "clean gate" without the exposure note; "confirmed on another captioner's data" as independent evidence; "82 of 91 repaired" without "perfect gate" and the stricter 75; "human evaluation" for any judge number; percentages of hallucination removed as a headline.
**If U's interval includes zero:** report it as the primary result and do not promote CHAIR_i, the +VQA gate, or CEM+ in its place.

## 7. Before the freeze
The single most valuable step is **A**, a complete freeze with a commit, together with the three-line fix **B**. Then declare in the protocol, before the read: removals-only U, the LVIS-validation and outside-VG strata, and the stricter repair count, all descriptive.
No further method work: nothing here calls for a new variant, and dev has been read too often to judge one. The Flickr8k test with B0 and GIT drafts, judged blind, stays the best evidence free of the COCO exposure in C; do not drop it for time.
