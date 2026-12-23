# Final submission: 31 December 2026

Deadline and requirements: [CS415 final submission announcement, 22 Dec](https://sucourse.sabanciuniv.edu/plus/mod/forum/discuss.php?d=96980#p130849). One submission per group; IEEE two-column LaTeX PDF, maximum 5 pages; recorded presentation/demo maximum 10 minutes, every group member participates. No late submission.

## Current evidence and honest status (23 Dec)

- **B0/Look/Check:** existing results and frozen bundles; synthetic and reference-proxy metrics are not factuality gains.
- **Human pilot:** 101/304 images, one annotator. The 8.1% natural-rate estimate is 3/37 random claims (wide interval); 37/48 judged removals have a referent. Do not report all 348 nouns as the natural error sample. No kappa, adjudication, P6 or independent test result yet.
- **S4 record migration:** a verified 20 Nov run exists in repo results, but the data-v1 release contains old records and the Colab replay disagreed on a sign claim. Verified artifact required; do not bypass the decision guard.
- **Retell:** first historical runs measured model output sensitivity to evidence presence, not useful evidence content. The latest S4 action/substitute pathway is implemented but not trained/evaluated; the training guard remains closed. No claim that LCR beats B0 on hallucination until measured.

## Priorities (proposed internal schedule, not externally imposed)

| Target | Deliverable / stop condition |
|---|---|
| 23–24 Dec | Retrieve archived verified S4 record file from data owner or run 48 dry-run and 39 on matching environment. Publish versioned record patch + checksums only after zero decision drift and passing contract. |
| 23–26 Dec | Finish remaining 203 images and obtain independent second labels on all 304; adjudicate and score using original key only after blind labels collected. Report disagreements, uncertainty, sample sizes. |
| 26–27 Dec | Run P6 on verified S4 (same focus identities; refresh witness box only), evaluate removal/replace precision and distinguish invented from misidentified. Do not tune on pilot then claim those same labels as independent results. |
| 27–29 Dec | If S4 evidence and train/held-out split are approved, run matched Retell vs B0+ and real/masked/false evidence interventions, no test-based checkpoint selection. Include B0 and B1; report unavailable ablations explicitly. If gate/content effect remains absent, report negative result rather than fabricate improvement. |
| 29–30 Dec | Final five-page report, concise figures and one table with genuine results, qualitative successes/failures, contribution appendix; record ≤10-minute demo with actual image input, draft, Look/Check evidence and Retell output (or explicitly show current pipeline if training incomplete). |
| 31 Dec | One group submission; leave time for upload. |

## Five-page structure

1. Introduction / related work / question (about 1 page).
2. Method diagram and key equations (about 1.5 pages).
3. Results + limitations (about 2 pages): Look localization; proxy S4 table and real human sample; Retell vs matched controls and interventions. Show both successes and failures. Include only actually obtained results and label validation/B/test split.
4. Conclusion / contribution appendix / references in remaining space (fit to actual page count).

Data-set-derived images and annotation cards are for the private group report/demo channel, not public Git. Keep numeric tables, source and abstracted figures public. Do not expose the blind key until independent annotation is done.
