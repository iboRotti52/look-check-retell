# Trained Retell as the main writer (agent "retell", 25 Dec 2026)

## Answer
**Not with the weights we have; perhaps with one new training, which is written and tested but NOT run on a GPU.**
- CEM+ first, verified by the present Check, then the present order: CHAIR_i equal, but the blind judge prefers the present system: over all 102 captions that differ (cocodev beam 24 + GIT 30, cocofit 48) **21 better / 54 worse / 27 tie, -0.49 [-0.75; -0.23]**. Not "at least as good". Against the draft it is still 63/13/26.
- **Correction:** "tied with the frozen writer before the blind judge" (protocol, 24 Dec, 10/5/177) must not be used: the two captions were identical in 167 of the 192 images.
- CEM+ does obey. Its first candidate passes the second Check more often: 68 % against 46 %, +22 points [11; 32] (cocodev, 100 doubted words with a stored text). It loses because it cuts and generalises ("a polar bear is swimming" -> "a white furry animal is swimming"): its "remove" target was a cut sentence.
- Flickr8k validation: no stored CEM+ text exists there; unknown until the GPU run.

## Numbers (stored.json; actions included; cocofit was read before, cocodev is the check)
| CEM+ first - present system | beam | GIT | cocofit beam |
|---|---|---|---|
| doubted words / with a CEM+ text | 87 / 46 | 77 / 54 | 133 / 72 |
| first candidate passes: CEM+ / frozen | 27 / 13 | 41 / 33 | 56 / 25 |
| CHAIR_i, present -> CEM+ first | 1.682 -> 1.653 | 1.371 -> 1.376 | 1.540 -> 1.546 |
| U difference | -0.40 [-0.75; -0.15] | -0.55 [-0.90; -0.25] | -0.60 [-0.97; -0.30] |
| CIDEr difference | -0.0033 [-0.0083; 0.0006] | -0.0035 [-0.0068; -0.0006] | -0.0031 [-0.0065; -0.0002] |
| judge (judge_flickr_retell.json) | -0.54 [-1.17; 0.17] | -0.57 [-1.00; -0.10] | -0.42 [-0.73; -0.10] |
Fair pair, no fallback ("else the draft"), same words (tmp/exam_storedcheck.json): CHAIR_i CEM+ - frozen -0.42 [-0.73; -0.12] beam, -0.22 [-0.44; -0.02] GIT; U +0.10 [-0.40; 0.60] and -0.15 [-0.65; 0.30]. So the trained one removes more in its own words and does not say more. Not judged.

## Why the eye trainings failed and CEM+ worked
1. **Not the gates.** They end at 0.02 in CEM+ as well; gate x weight norm of the failed paired training is as large (tmp/w.py). A larger rate for the gates is not the repair.
2. **The loss looked in the wrong place.** The target caption parts from the draft BEFORE the wrong word in 77 / 75 / 85 % (beam / n1 / n2; tmp/why.py on cocofit pools, a stand-in: the training pairs are not on this Mac), in the median at word 1, while the wrong word is word 5-7. The record names an object; the choice it had to explain was the first word of the sentence. And the loss averages all words.
3. In the unpaired version the target could be guessed from the image (protocol, 23:59).
4. CEM+'s margin compares the same word, same image, same prefix under two records. The ablation agrees: keep->remove changes the word's presence by -0.8 points with CE alone, -37 with the cut target alone, -71 with the margin (results/retell_interventions_B_cal.json).
Points 2-3 are my reading of the evidence; the ablation supports 4, only the new run can test the whole.

## Recommended: one training, "two answers at one place" (design and gates below; rt.py)
Half B of Flickr8k, the captioner's drafts, records of the present Check (all 80 objects, so no word without a record), Look's place in the record and enlarged in the image. The draft is locked up to the doubted phrase, exactly as in use; two whole continuations; only the record decides. If G4 fails, the honest sentence is: "a trained evidence pathway learns to obey Check, but the frozen captioner, verified by the same Check, writes the better repair."

## Run
Upload to /content: output/colab_retell/{exam_job,flickr_job}.tgz, explore/flickr/retell/tmp/retell_two_job.tgz (made by pack.sh), output/colab_retell/parts/tagger.part-* (and cemplus.part-* for the optional row).
    cd /content && tar xzf exam_job.tgz && cd job && tar xzf ../retell_two_job.tgz
    bash explore/flickr/retell/run_rt.sh setup && bash explore/flickr/retell/run_rt.sh two        # -> out/retell_two.tgz
    bash explore/flickr/retell/run_rt.sh cemplus                                                    # optional: CEM+ on all words, Flickr8k included -> out/retell_cemplus.tgz
Then on the Mac, in the project folder: tar xzf retell_two.tgz, and
    LCR_DEVICE=cpu .venv/bin/python explore/flickr/retell/exam_rt.py two                            # G1 is in two_report.json; G2, G3, own-text share here
    .venv/bin/python explore/flickr/retell/read_judge.py make flickr_retell_two explore/flickr/retell/tmp/judge_two_first.json B0 LCR trained
    bash explore/learned/astra_judge.sh flickr_retell_two && .venv/bin/python explore/flickr/retell/read_judge.py flickr_retell_two trained LCR        # G4
    the same with TAG flickr_retell_strict, tmp/judge_two_strict.json, arms B0 frozen trained; read: trained frozen                                   # G5
I used 102 of my 200 judged images; G4 and G5 can need up to 160 each, so they need your decision.
Shared text to change: the 24 Dec entry that calls loop and CEM+ indistinguishable, and every sentence built on it.

## What could be wrong
- Nothing of rt.py has run with real weights or on a GPU. Tested: 8 tests with a tiny random BLIP (test_rt.py), also from the unpacked job in an empty folder; exam_rt.py reproduces stored.json from the stored texts. The time is not measured: places stops at 10 minutes and training at 11, but the eye on half B, the texts and the setup have no clock, so "under 30 minutes" is likely for `two` without setup, not shown.
- The stored CEM+ candidates cover only words in its list; the frozen first candidate takes Look's place from the present system, CEM+'s from the S4 record. rt.py removes both differences.
- One AI judge, one seed of CEM+, and only 54 of the 102 judged captions are from cocodev; the beam interval alone includes 0.
- The present Check was trained on COCO; "trained on Flickr8k" is then true of Retell only. With the Flickr8k-only Check, 2,500 images of half B were its training images and must be left out here.
- Flickr8k validation has 18 doubted words for our captioner (90 for GIT): too few for a claim about ours alone.
- G3's length test is weak: CEM+ would pass it (10.2 against 10.6 words). G4 decides.

## Written before any new number (time below)
Known when this was written: seeing_edits.json (old loop, before spelling and actions): loop - CEM+ first: U +0.35 [0.05; 0.70] beam, +0.55 [0.25; 0.90] GIT; judge_seeing_dev.json: 10 better / 5 worse / 177 tie. Gates of CEM+ and of the failed trainings (logs).

A. Stored CEM+ texts (zoomed_*.json) as the first candidate of the PRESENT system (spelling, present Check, actions), cocodev beam + GIT.
   Expect: CHAIR_i equal within 0.15; U lower by 0.2-0.6 because fewer right objects are added; most captions identical.
   Drop "main writer" if CHAIR_i rises by more than 0.3, or CIDEr falls by more than 0.005 (upper end of the interval below 0).
B. Reach: share of the doubted words for which CEM+ has a text at all. Expect about 60 %; the rest are words outside its list. Without a rule for those, "the trained Retell does the repair" is not a true sentence.
C. First-pass rate: the first candidate passes the second Check. Expect trained >= frozen (it is told what not to say). If trained < frozen by more than 5 points, the evidence buys nothing in the loop.
D. Why the eye trainings failed. Hypothesis: not the size of the gates (CEM+ ends equally small), but that the loss is an average over all words while the evidence decides one of them, and the sentence can be guessed from the image. Refuted if CEM+ has clearly larger gate x block weights.
E. New training target "another human caption of the same image that does not name the word" instead of CEM+'s cut sentence. Expect it to exist for > 60 % of the withdrawn words and to keep more other objects than the cut. Drop the training if it exists for < 40 % or keeps fewer.
Written: Fri Dec 25 09:22:15 +03 2026

## Results A-D(first half), stored files (stored.json; CPU) and the reading of the blind judge, written BEFORE the sheets were judged
CEM+ first: CHAIR_i equal (1.65 / 1.68 beam, 1.376 / 1.371 GIT), U -0.40 / -0.55 / -0.60 (beam / GIT / cocofit), as expected. First candidate passes the second Check: 27/46 against 13/46 (beam), 41/54 against 33/54 (GIT), 56/72 against 25/72 (cocofit). Reach 46/87, 54/77, 72/133.
Judge (Astra, TAG flickr_retell): all captions in which "trained first" and the present system differ, cocodev beam 24 + GIT 30 (check) + cocofit 48. Arms B0 / LCR / trained.
Reading: "as good as" is said only if the lower end of the 95 % interval of (trained - LCR) is above -0.25 points (a quarter of the +0.94 that the whole system gains over the draft) AND it does not have more than 3 additional captions with an absent object. Otherwise "slightly worse" and the new training must repair that.

## Judge result (judge_flickr_retell.json) and what follows from it
CEM+ first against the present system, all 102 captions that differ: 21 better / 54 worse / 27 tie, -0.49 [-0.75; -0.23]; beam -0.54, GIT -0.57, cocofit -0.42. Absent objects 23 -> 17. The written condition fails: CEM+ as it is does NOT become the main writer.
The older "tie" (10/5/177) was diluted: the two captions differed in only 25 of those 192 images.
D (parting place): in cocofit's wrong drafts the target of retell_eye parts from the draft BEFORE the wrong word in 77 % / 75 % / 85 % (beam / n1 / n2), at word 1 in the median, the wrong word is word 5-7. Gates: tanh gate x |WV| of the failed paired training is as large as CEM+'s (tmp/w.py): gate size does not explain the failure.
E: another human caption without the word exists for 48 % of the withdrawn words (expected > 60 %: wrong), CEM+'s cut for 44 %; cut 8.3 words, other caption 11.4. My written drop rule (< 40 %) was NOT met; I drop it all the same, because another caption is another sentence from its first words on and so repeats problem D (reasoned, not measured).
New design, written before any code ran: "two answers at one place" (rt.py).

## Design "two answers at one place" and its gates (written before rt.py had run anywhere; its first test ran at 09:27)
Training = use. For a claimed object X of a draft on half B: the draft is locked up to X's phrase; two continuations of the SAME prefix for the SAME image are the two targets: the draft's own ("keep X") and a sampled one without X in which the Check believes every object, the one that keeps most of the draft's believed objects ("remove / replace X"). Only the evidence tells them apart, the captions part at or soon after the first scored word, nothing before it is scored, and both answers are whole captions (CEM+'s was a cut one).
Loss = CE(own evidence) + 0.5 x margin(1 nat) of the parting words under exchanged evidence (CEM's margin, its two constants unchanged). Gates, rate 1e-4 and blocks as before. One run, no search.
Gates, in this order; the first that fails ends the attempt:
 G1 obeys (300 held-out places of half B): X written under "keep" minus under "remove" >= 50 points, and "none" minus "remove" > 0.
 G2 first pass (doubted words of cocodev beam + GIT and Flickr8k validation + GIT): share of first candidates that the second Check accepts, trained - frozen (same prefix, same crop, same beam, no evidence), interval above 0.
 G3 not poorer (cocodev): CHAIR_i <= present + 0.15 and mean length of the changed captions >= 90 % of the present system's.
 G4 blind judge, every caption that differs from the present system (at most 160, random): lower end of (trained first - LCR) > -0.25 and at most 3 more absent objects -> the trained Retell becomes the main writer. Otherwise it stays a second row and the report says so.
 G5 the sentence "the trained Retell does the repair" needs G4 and: at least 60 % of the changed object repairs are its own text, and "trained, else the draft" beats "frozen, else the draft" in the judge (interval > 0).
Expected: G1 passes (70 %), G2 passes (75 %), G3 passes (65 %), G4 about even (45 %), G5 40 %.
