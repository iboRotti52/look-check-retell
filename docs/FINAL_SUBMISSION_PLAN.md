# Final submission: 31 December 2026

Deadline and requirements: [CS415 final submission announcement, 22 Dec](https://sucourse.sabanciuniv.edu/plus/mod/forum/discuss.php?d=96980#p130849). One submission per group; IEEE two-column LaTeX PDF, maximum 5 pages; recorded presentation/demo maximum 10 minutes, every group member participates. No late submission.

## Current evidence and honest status (23 Dec)

- **B0/Look/Check:** existing results and frozen bundles; synthetic and reference-proxy metrics are not factuality gains.
- **Human pilot:** 101/304 images, one annotator. The 8.1% natural-rate estimate is 3/37 random claims (wide interval); 37/48 judged removals have a referent. Do not report all 348 nouns as the natural error sample. No kappa, adjudication, P6 or independent test result yet.
- **S4 record migration:** a verified 20 Nov run exists in repo results, but the data-v1 release contains old records and the Colab replay disagreed on a sign claim. Verified artifact required; do not bypass the decision guard.
- **Retell:** first historical runs measured model output sensitivity to evidence presence, not useful evidence content. The latest S4 action/substitute pathway is implemented but not trained/evaluated; development entry point is prepared for verified S4 records; it still refuses stale artifacts. Human labels are NOT a prerequisite for training. B_cal diagnostics are not independent of S4 calibration. No claim that LCR beats B0 on hallucination until measured.

## Priorities (proposed internal schedule, not externally imposed)

| Target | Deliverable / stop condition |
|---|---|
| 23–24 Dec | Retrieve archived verified S4 record file from data owner or run 48 dry-run and 39 on matching environment. Publish versioned record patch + checksums only after zero decision drift and passing contract. |
| 23–27 Dec | Once verified S4 is available, run the automatic B-only Retell preflight and matched Retell vs B0+; real/masked/false evidence interventions, fixed final epoch. Report B_cal diagnostics as development; reserved validation only after protocol is frozen. Include B0 and B1 where available. |
| 26–29 Dec | Optional only after automatic outputs: use the existing 101-image pilot if the key can be released after blind labels close. P6 requires human boxes and a verified S4 artifact (same focus identities); additional labels or a second annotator only if needed for a specific claim or stronger uncertainty estimates. No tuning on pilot. |
| 29–30 Dec | Final five-page report, concise figures and one table with genuine results, qualitative successes/failures, contribution appendix; record ≤10-minute demo with actual image input, draft, Look/Check evidence and Retell output (or explicitly show current pipeline if training incomplete). |
| 31 Dec | One group submission; leave time for upload. |

## Five-page structure

1. Introduction / related work / question (about 1 page).
2. Method diagram and key equations (about 1.5 pages).
3. Results + limitations (about 2 pages): Look localization; proxy S4 table and real human sample; Retell vs matched controls and interventions. Show both successes and failures. Include only actually obtained results and label validation/B/test split.
4. Conclusion / contribution appendix / references in remaining space (fit to actual page count).

Data-set-derived images and annotation cards are for the private group report/demo channel, not public Git. Keep numeric tables, source and abstracted figures public. Do not expose the blind key until independent annotation is done.

## Automatic-only next run (23 Dec)

No new annotation, key or human boxes are needed for the following development run. Inputs: Flickr8k train parquet (five existing captions per image), cached train BLIP embeddings/OWLv2 proposals and calibrated queries, decoder A, frozen S4 bundle and migrated B JSON verified by script 39, confusion table. Missing/incorrect record hashes stop the run. A versioned artifact from the data owner is preferable to forcing a replay with decision drift.

```sh
python scripts/39_verify_lcr.py --mode check4
python scripts/06_train_retell.py --mode ours --attn lcr --preflight
python scripts/06_train_retell.py --mode b0plus --attn lcr --tag s4_dev_smoke --limit 16 --epochs 1
python scripts/06_train_retell.py --mode ours --attn lcr --tag s4_dev_smoke --limit 16 --epochs 1
# If both smoke runs pass, freeze schedule and run full B development:
python scripts/06_train_retell.py --mode b0plus --attn lcr --tag s4_dev
python scripts/06_train_retell.py --mode ours --attn lcr --tag s4_dev
```

The smoke run is only an execution check, never an experiment result. The current branch supports only ours and B0+ until detector-selected S4 and tag controls have matched evidence contracts. Do not use historical rec_det as a matched S4 control. BLEU/CIDEr/RUOR and caption behavior are automatic proxies; they do not establish factual hallucination improvement. Look vs detector can use existing automatic localization/proxy results; Look vs human boxes needs the blinded pilot key after label collection closes. No new human evaluation unless the team identifies a specific scientific need.
