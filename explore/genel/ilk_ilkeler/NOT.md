# First principles: is there a third jump? (agent "ilk_ilkeler", 25 Dec 2026)
All judges are AI (Astra, blind). Expectations and conditions, written before each result: BEKLENTI.md.

## Answer
**There is one more indirect question: the choice.** Check asks "is it there?". Among the candidates that pass, Retell takes the first in order, or the one the captioner finds most probable: the witness that was wrong. The word eye, trained already, can be asked directly: "which sentence would people say of this picture?" Its test for this job (protocol 23:25, test 2) has no result anywhere.
- **As a rule for every image: no.** CIDEr +.154 on cocodev, but the judge 33 / 29. CIDEr is a trap here too.
- **As the choice on images that Check already doubts: promising, one judge round missing.** CPU only, no new GPU step. Not proven: if judge 3 is not run or fails, freeze the present system.

## Numbers
| | images | CIDEr against LCR | judge, say against LCR | absent LCR -> say | file |
|---|---|---|---|---|---|
| every image, cocofit (weight chosen here) | 540 with stored pools | +.138 [.096; .179] | 48/20/32, +.52 [.27; .77] | 20 -> 5 | tmp/deep_fit.txt, judge_ilk_ilkeler_say.json |
| **every image, cocodev, frozen rule** | 582 with stored pools | +.154 [.117; .189] | **33/29/38, +.13 [-.13; .39]: failed** | 14 -> 7 | dev.json, judge_ilk_ilkeler_dev.json |
| only doubted, cocofit beam | 133, 88 change | +.166 [.073; .257] | – | – | doubted.py fit |
| **only doubted, cocodev beam** | 87, 49 change | +.127 [.035; .215] | not judged | – | doubted.py dev |
| **only doubted, cocodev GIT** | 77, 57 change | +.124 [-.004; .255] | not judged | – | doubted.py dev |

(Judged: 100 random changed images per round. The images with stored pools are harder than average.)
- Subgroup, seen afterwards: object-doubted images inside the two rounds: 21/3 (cocofit), 7/5 (cocodev). The second is small and undecided.
- What carries it (tmp/ablate_fit.txt, cocofit): another picture's eye -.256; common words alone -.038; captioner alone +.012. So it is the picture, not the style. Without Check CHAIR_i is 7.9 instead of 2.1: both questions are needed.
- Over all 3,000 cocofit images (controls_cocofit0.json): U 6.13 -> 6.80, CIDEr +.007 [.003; .011], CHAIR_i 1.54 -> 1.47. Look adds nothing measurable: CIDEr +.001 [-.001; .003] against no Look.

## What nobody had noticed
1. **The repair is solved, the "when" is not.** Where the judge found an absent object or a broken sentence in LCR's caption, "say" won 34 of 38 (1 worse). Where it found neither: 47 better / 48 worse. More repair power buys nothing; knowing which caption is wrong does.
2. **After the repair the object eye has nothing left to say:** its lowest belief separates faulty from clean captions with AUROC .48 on the 200 random ones (tmp/faults.txt). The word eye's lowest use: .68.

## Directions and their bounds
| direction | bound | verdict |
|---|---|---|
| A. choose by "would people say it" | oracle CIDEr of 6 stored captions +.171 | above |
| B. one Check for the whole caption, taught by 2,759 stored verdicts | the 38 faulty of 200 | AUROC .74, .75 was required: dropped, best future work |
| C. counts, "say it and go on" | 12 of 200 captions | not tried |
| D. better captioner / E. other threshold | not computed | – |

## What to run
1. Judge 3, about 1 minute; sheets are ready (106 captions, beam + GIT):
   `bash explore/learned/astra_judge.sh ilk_ilkeler_doubt && .venv/bin/python explore/genel/ilk_ilkeler/read.py ilk_ilkeler_doubt`
   **Take it only if** say against LCR has better > worse, interval above 0, and not more absent objects.
2. If it passes: move `idf`, `fit`, `choose`, `rows` of `say.py` into `explore/learned/lcr_rows.py`, make "say" the system row and keep the present order as a control; give no_look and elsewhere the same choice (say_no_look, say_elsewhere). Put `say_idf.json` into FILES of `exam.py` before the freeze. `rand` keeps the old choice (no stored pool): say so. Then repeat the rehearsal score and the Flickr8k validation judge; the 200/25 and 139/22 belong to the present order.
3. If it fails: change nothing; findings 1 and 2 still belong in the report.

## What could be wrong
- The word eye learned from COCO captions; on Flickr8k this choice was never read (its word-eye file is not on this Mac).
- It prefers plainer sentences: 10.1-10.4 words instead of 10.7. The judge punished lost details.
- The verb floor (.2), the 5-word minimum and the cut-off list were set by hand, not tested. Weight 1 was the best of six on cocofit.
- Look's rewrite is chosen 9 times in 87 (beam) and 10 in 77 (GIT). If the text must rest on Look, that speaks against the change.
- test_say.py covers the formula only; say.py gave the same 106 captions as doubted.py.
- The 34/1 split uses the same verdict twice: a caption marked faulty also gets a low score, so part of the gain is regression to the mean. An independent second reading would give the honest size.
