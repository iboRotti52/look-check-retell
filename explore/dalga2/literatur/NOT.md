# Other people's work (agent "literatur", 25 Dec 2026)

## Answer
1. **One paper is closer to our system than anything we cite: CEBC (ACL 2026).** Own candidates (greedy, beam, samples), an outside witness for every object, a threshold from a small labelled set, the caption left alone when it is safe, otherwise choose or edit. It must be cited, and "choose among the captioner's own captions with an outside verifier" must not be called ours.
2. **Our gain rule is an accounting identity that others have published** (Reitich 2026; Yang et al. 2025; the net benefit of Vickers and Elkin, 2006). Cite it, do not claim it.
3. **What still looks like ours** (not found in this search; do not write "first"): one fixed writer with only the witness exchanged, from an untrained one to 79,000 labels, reading the gain of the *repair*; the same repair with the attention's place, another place and no place; blind judges on what was made better AND worse; the same Check on five captioners.
4. **The idea for what is left:** a Check for whole phrases, taught by faults that people marked in real captions (M-HalDetect, public). **I do not recommend it before the freeze:** the same matcher that sees those faults (.74-.76) is at chance on our own captions (.48-.54), so what it learns there may not carry over. The human labels themselves are useful now, without training (next section).
5. For **numbers** the literature backs what agent "sorulmayan" has ready: ask the number against its neighbours, not the caption as a whole (Paiss et al., 2023). Its judge round waits: the user has paused Astra entirely, also after 14:22.

## New: a human exam of the eye, no training (human.json; BEKLENTI.md written before)
M-HalDetect: people marked each piece of InstructBLIP descriptions right or wrong. 434 of its pictures are in cocofit / cocodev. Another captioner, longer texts: this tests Check, not our captions.

| | cocofit | cocodev |
|---|---|---|
| pieces / marked wrong | 5,638 / 1,509 | 3,263 / 854 |
| wrong pieces that name an absent COCO object | 25% | 24% |
| wrong, but every COCO object named is there | 44% | 43% |
| wrong, no COCO object named | 31% | 33% |
| eye against people, pieces with a COCO object (AUROC) | .642 [.602; .678] | .646 [.587; .698] |
| COCO's own truth against people, same pieces | .645 [.617; .671] | .647 [.612; .681] |

- **Three quarters of the faults people mark are not absent COCO objects.** Same picture as our own 26 of 38 never asked.
- My written bar failed: I expected .80, and wrote "below .65 the .99 is mostly the definition". The eye is as good as the definition it learned, and that definition covers only part of what people call wrong. The .99 must always be written as "against COCO's definition".
- Read afterwards, few cases, pieces with exactly one object: where eye and COCO's truth disagree, people side with the eye. Eye "absent", COCO "there": 17 of 29 and 9 of 13 marked wrong; eye "there", COCO "absent": 24 of 53 and 13 of 37. Both "there": 21% and 20%; both "absent": 69% and 75%.

**BLIP-ITM, untrained, on the same pieces** (only the 226 + 90 pictures that are on this Mac; the 90 are not a random part):
| AUROC | cocofit | cocodev |
|---|---|---|
| all pieces | .762 [.739; .786] | .741 [.694; .784] |
| pieces that name no absent object (what nobody asks) | .724 [.698; .750] | .696 [.645; .745] |
| pieces with a number word, none absent | .703 [.636; .772] | .705 [.595; .809] |
| the same pieces with another picture (control) | .392 | .363 |
| wrong among the most doubted tenth (base rate) | 66% (27%) | 60% (25%) |

I had expected .62, so it is better than I thought, and it does look at the picture. With the wrong picture it falls *below* .5: a wrong piece is the more plausible sentence, as HalDec-Bench also found.
**But** on whole captions of our own captioner it is at chance: .48 (agent "sorulmayan", 200 random) and .54 [.48; .59] on 469 stored drafts (sibling.py, looked at afterwards). Three differences could explain it: its sister model wrote the captions, whole sentence against piece, AI against human labels. For GIT only 29 drafts are stored, too few to tell. Undecided.

## The findings and their nearest relatives
| Our finding | Known | We confirm / contradict | Perhaps new |
|---|---|---|---|
| **Gain of repair from error rate and quality of Check** | Reitich 2026: change = (1 - p0) c - p0 g, exact, break-even, tried on held-out data; pooled rates fail when the mix changes. Yang 2025: accuracy after a round from two rates. Vickers 2006: benefit = right alarms minus weighted false ones. Stroebl 2024: false passes of the verifier cap what resampling can give | Confirm. Our failure on new captioners (0/3) is what Reitich reports for a changed mix | Only the split into witness (TPR, FPR) and writer (a, b), in captioning. A tool, not a contribution |
| **Ask the object question directly, few labels** | CHAIR 2018 trained this classifier for analysis; JAMES 2026: 500 pictures are enough to *detect*; Dave 2021: detector scores are not comparable between classes and calibration helps; CLOSE 2026: asking a large model separately whether the object is there gives .90-.95 without labels | Confirm, also our correction (thresholds per object explain much of the untrained eyes' weakness) | The curve in repair gain, not in AUROC |
| **Silence is not absence** | Misra 2016: the most under-reported COCO objects are mentioned about half as often as they appear; they split "is there" from "would be said". Cole 2021: training when only positives are known | Confirm; our 58 of 76 is the same effect seen from the captioner's words | Little: the effect on a Check for repair |
| **A good place from attention does not improve the repair** | Brady 2026: attention mass on the object up to 12 times higher, no consistent gain on eight benchmarks; attention pushed to wrong places does no harm either. Liu 2026: right region, wrong answer | Confirm, by another road (they train attention, we use the place in the repair). **Against us:** Liu gain accuracy by highlighting the attended region; in SSAV 2026 the agreement of places lowers CHAIR_i a little (8.8 -> 8.2), but these are places of a *detector* over four wordings | The four controls inside a repair. Best support for our negative result: Brady |
| **CHAIR and CIDEr against a judge** | CHAIR's own Table 5: CIDEr .28 with people, .32 with CHAIR added. THumB 2022: most automatic metrics rank people's captions below machines'. CapArena 2025: CIDEr agrees with people in .38 of battles and ranks models backwards (-.28); AI judges .61-.63, people among themselves .68 | Confirm. It also supports an AI judge, with its limit | A case in which CHAIR-type gain rises and the judge says worse (23/42) |
| **A trained pathway obeys evidence only with a counterfactual margin at the word** | See or Guess 2024 (loss on counterfactual pictures, on BLIP), KAFT 2023 (counterfactual contexts), Miao 2021 (margin at the word) | Confirm in part. "Only" is too strong: 38 points true-false, but 16 true-unsaid (we wrote 25), one seed, and the writer is worse (21/54) | The evidence of one claim as the thing altered; say "adapted" |
| **Choosing among own captions, outside witness** | **CEBC 2026**; TLC 2024 (first beam whose words pass); Self-Validation 2026; Sabir 2022 (re-ranking by the picture's visual context); Gunjal 2024 (best of 64 with a trained judge) | Confirm. CEBC: choosing alone CHAIR_i 2.30, with editing 1.62; editing every caption lowers the caption scores, as our "every image" rule did | Judging better and worse; which step brings what |

Also useful: **VGD 2026** (AAAI 2027): the same repair costs the better captioner more true objects (coverage LLaVA 51.0 -> 50.8, Qwen2-VL 68.4 -> 55.6), like our BLIP-2. **Cao Q. 2026** (Mathematics): says that finding an unsupported statement is no proof that editing it helps; counts right and wrong interventions as we do; in 50 real captions their policy changes none.
CEBC's evidence is DETR, itself trained on COCO, so its witness is also "taught". I would cite its design, not its numbers: some ablation rows are labelled "expected", its CIDEr is a "lite" one, 500 pictures.

## The one idea: Check for phrases, taught by people's marks
**Why this one.** On real faults matchers are weak in the literature (HalDec-Bench 2025, average AUROC: BLIP .53, Qwen2.5-VL-7B .62, best open model .72, GPT-5 .78). TRACED (ICLR 2026) reaches 90% with BLIP-ITM, but on *inserted* errors. So real faults with labels are needed, and we have only 2,759 AI verdicts.
**Data.** 14,143 descriptions, 3,454 val2014 pictures, 51,979 right and 21,554 wrong pieces, median 10 words, like our captions; 23% of the wrong ones contain a number word, 27% a position, 13% a common action (bound.json; word lists, rough). CC BY-NC 4.0.
**How it plugs in.** `Check` gets a second question, "is this phrase true?", from BLIP-ITM with a new wrong/right head, trained on the pieces (drop "analysis" and "unsure"). For our captions: cut into phrases, P(wrong) of the worst phrase = one more signal beside the 13 of `fault_eye.py`. The most doubted 10% go to the present repair ("say" among captions Check believes); Look shows the place of the doubted phrase. Nothing else changes.
**Leak rule.** Remove every Karpathy val and test picture before training: 434 are known, about 426 more expected in the test part (I did not open that list). About 2,600 pictures stay.
**Cost.** One script and one unattended GPU job; 20-30 minutes is a guess, not measured. Then one judge sheet.
**Gates.** (1) Before any GPU: untrained ITM on *phrases* of our own judged captions must beat .60; if not, stop, because the teacher does not speak our captioner's faults. (2) After training, cocodev pieces that name no absent object: clearly above the untrained .70. (3) On the 200 random captions: gain over the 13 signals with an interval above 0, precision >= .41 in the top 10% (the bar of agent "sorulmayan"). (4) Blind judge, better > 2 x worse.
**What it can buy** (bound.py; arithmetic with an assumed bell-shaped score and the measured effect of a rewrite, optimistic): faulty captions 19% -> 15.3% at AUROC .74, 13.5% at .80, 12.4% at .85, 11.1% at .95. So a better detector is worth about 2 points, and a near-perfect one still leaves 11%, because the rewrite cleans only two thirds. Agent "ne_zaman" comes to the same picture with other numbers (14.5-17.3% now, 7-10% at best); its rates are the safer ones.
**Second choice:** SHEEP / SHROOM-Visions 2026 (span labels incl. miscounting, pictures not from COCO, CC BY-NC); questions and answers rather than captions, so further away. HalDec-Bench would be better than both, but I found no working download.

## What the main session should change
1. Cite CEBC, Reitich, Brady, Misra, CapArena; BibTeX in `new_refs.bib` (22 entries; refs.bib not touched). Eight works named here are in `report/refs_new.bib` but not in `refs.bib`: petryk2024simple, cao2024see, zohrabi2026haloprobe, liu2026countering, bucciarelli2026text, li2023large, peng2025mitigating, wu2025generate.
2. Sentences that are safe:
   - "Choosing or editing captions under an external object verifier is known (Petryk et al., 2024; Mishra et al., 2026); we ask how much of the gain comes from the verifier, holding the writer fixed."
   - "The gain follows the usual accounting of corrections and corruptions (Yang et al., 2025; Reitich, 2026)."
   - "In line with Brady et al. (2026), a well-placed attention map did not make the repair better."
3. Add the human exam as one line, with its limit: only a quarter of the faults people mark in such texts are absent COCO objects.

No judge was called for this note and no sheet is waiting; gate 4 of the idea needs a judge only if gates 1-3 pass.

Files: BEKLENTI.md, bound.py/.json, human.py, controls.py, sibling.py -> human.json, test_human.py (2 pass), new_refs.bib. Raw M-HalDetect files are not in the project; `human.py eye <folder>` needs train_raw.json and val_raw.json from github.com/hendryx-scale/mhal-detect. No shared file changed, no test picture or caption used.

## Read how far
No paper from first to last page. **Method and results sections in the original text:** CEBC, Brady, HalDec-Bench, Cao Q. (Mathematics), Gunjal, Reitich (§1-3). **Parts:** Yang 2025 (§1-2), Stroebl (§1-2), Misra (§1, 4.1), SSAV (§1-3, ablation), CapArena (Table 2), CHAIR (§2.2, Table 5), CLOSE and VGD (abstract, main table), THumB (abstract, first page), Liu 2026 (§1-2 start), GAVEL (§1-3), SHROOM-Visions (§1-3). **Abstract only:** Dave, Sabir. **Search summary and official record only:** Cole, Vickers, Paiss. **Through a third party's summary and the official abstract:** TRACED. TLC, See or Guess, KAFT, Miao, Self-Validation, JAMES: from our earlier notes, not read again except passages.

## What could be wrong
- "Not found" means about twenty searches in one morning.
- arXiv papers of 2026 (Reitich, SSAV, CLOSE, HalDec) are not known to be reviewed; Brady is a workshop paper.
- The marks of M-HalDetect are noisy (the annotators were allowed to skip words; "there are no people" counts as naming a person in my reading, which lowers both rows of the table). Intervals are by picture. Of the 434 pictures cocofit was used to fit the eye's scale; cocodev is the cleaner column.
- The bound uses verdicts in which the same reading said "faulty" and "better": regression to the mean makes it too good.
