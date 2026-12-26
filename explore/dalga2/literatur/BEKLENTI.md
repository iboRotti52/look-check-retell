# Written before any score of mine (agent "literatur", 25 Dec 2026)
Seen before writing: the papers; the size of M-HalDetect (bound.json); that 268 of its images are in cocofit and 166 in cocodev. The arithmetic of bound.py was done first by hand; it is not a test and has no expectation.

## A free exam with HUMAN labels of natural faults
M-HalDetect (Gunjal et al., AAAI 2024): people marked every piece of InstructBLIP descriptions as accurate / inaccurate. On the pictures it shares with cocofit and cocodev no training is needed to ask whether what we already have sees what people call wrong. Test pictures are not touched: only file names in our fit and dev lists are used.
1. **The object eye.** Pieces that name a COCO object (CHAIR's words); score = lowest belief among them. Expectation: AUROC .80 (a piece can be wrong for another reason). Above .75 = the eye is confirmed by people who never saw CHAIR's definition. Below .65 = our .99 is mostly the definition; must be said in the report.
2. **Pieces that name no COCO object**: how many of the marked faults are there? (Nobody asks about them.) Expectation: a third.
3. **BLIP-ITM on every piece** (as agent "sorulmayan" uses it on whole captions; HalDec-Bench reports about .52 for BLIP on natural faults). Expectation .62. If it is under .65, an untrained matcher is no whole-caption Check for natural faults. Run only if the model lock is free, at most 5 minutes.
Stop: these three readings, once, no fitting. Descriptions of another captioner (longer, chattier): a statement about Check, not about our captions.

## After the first three readings (10:40), before the two controls below
Expectation 1 FAILED (.64, not .80). 2 held (.31/.33). 3 FAILED the other way: ITM reaches .76 (cocofit) and .74 (cocodev), not .62. Before I believe it (first 226 + 90 pictures that are on this Mac, not all 434):
- **Other picture:** the same pieces with the next picture of the same split. If ITM only likes certain sentences, this stays high. Expectation .56. ITM counts as seeing only if true minus other picture >= .10 with an interval above 0 in both sets.
- **Stored scores only:** pieces that name no absent object (the faults nobody asks about); number / colour / position / action words; inside one picture; ITM and eye together (sum of ranks, no fitting). Expectation for "no absent object": .70; number .60.
Stop after these. The gates of the training idea do not change.
