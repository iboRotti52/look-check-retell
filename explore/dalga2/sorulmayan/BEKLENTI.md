# Expectations and stopping rules (agent "sorulmayan"), 25 Dec 2026
Seen before writing: the notes of the first wave, faults.txt and fault_eye.txt (AUROC .66-.74 on the 200 random captions), and need.py (below). Not seen: any score of the sentence matcher (BLIP-ITM) on these captions.

## What precision is needed (need.py, stored blind verdicts, seen)
A rewrite by "say" of a caption that was right: 21% better, 35% worse, 84% still clean. Of one that was wrong: 78% better, 4% worse, 66% clean after. So:
- fewer faulty captions from a precision of about .20 on (.17-.51 with the random rewrites),
- **better : worse = 2 : 1 (the house bar) from .41 on** (.44-.67 with the random rewrites, which must drop a true object).
The base rate in random captions is .19 (after LCR) to .25 (draft). I take **.50** as the bar, with at least 5% of the captions doubted.

## One question
"Is this whole sentence the one that belongs to this picture, or does one of its nearest alternatives fit better?" Asked of a matcher taught with human captions of 113,000 COCO pictures and hard negatives (BLIP-ITM, never used on whole captions here; SigLIP 2 similarity was).
1. ITM alone on the 200 random COCO captions: I expect AUROC .70 (object .8, count .6). With the word eye: .77.
2. Contrast against the picture's own other captions: a little better than ITM alone (+.02).
3. Contrast of one slot (number, verb) on exam.json: number .75 (boxes had .92), verb .72 (?verb had .87).
4. The five human captions of the picture, read as a bag of words, as the teacher: .75-.80. A student of this teacher should not be expected to pass it.

## Stopping rules
- **Works** if, on the 200 random captions after LCR, the frozen combination (fitted on cocofit verdicts only) has precision >= .50 at 5-10% of the captions AND AUROC >= .75, and the matcher alone separates on Flickr8k validation too (interval above .5).
- Then: rewrite those captions with the best candidate that Check believes, on fresh cocodev images, sheets for the judge.
- **Fails** if precision at 10% is below .41, or if ITM adds nothing to the stored eyes (difference interval contains 0 and precision at 20 not higher). Then no GPU training is proposed on the strength of this signal; I report the limit.
- The 200 random captions were read by an earlier agent and their faults were printed on my screen; I choose nothing on them.

## Round 2 (10:24, written after round 1 and before any slot score of the random captions)
Seen: the matcher on the WHOLE caption is at chance on random captions (AUROC .50 COCO, .48 Flickr8k), also against the picture's other captions. Against its **nearest alternative in one slot** it is not: number .89 [.82; .95], verb .75 [.64; .84] on exam.json, untrained for this. So the question has to be a minimal pair. Expectation 1 and 2 were wrong, 3 was right or better.
**One question for every word:** put the words that the word eye finds most likely for this picture (same part of speech) into the slot, one at a time; numbers get the other numbers. Doubt = best alternative minus the caption itself; doubt of a caption = its most doubted slot.
Expected: AUROC .62 on the 200 random captions, precision at 20 about .40. The danger is the other true word ("jacket" / "coat"), with some 25 alternatives per caption.
**Works** if precision among the 20 most doubted of the 200 is >= .50 and AUROC >= .70. **Fails** under .41 at 20. In between: report, no change.
Development: census (120) and exam.json captions of cocofit. The 200 random captions are read once, with the variant chosen there.

## Round 3 (10:28, before any new caption is chosen; minimal pairs still running)
Seen (curve.py): the whole-caption reader of "ilk_ilkeler" (stored eyes as input, 2,759 stored cocofit verdicts as teacher) was dropped for AUROC .74 against a bar of .75. Read against the precision that a rewrite needs (.41), the same reader has .45-.50 among the 20 most doubted of 200 random captions after LCR (.70-.75 on drafts). So it may pay although it "missed". More verdicts would not help: the curve is flat from 1,400 on.
Test: the reader, inputs reduced on cocofit only (grouped cross-validation), doubts the captions above a cut that marks 10% of the cocofit LCR captions (no labels). Each doubted caption is replaced by the picture's stored caption with the lowest predicted fault that Check believes, if that is lower by a margin; else nothing changes. Sheets from cocodev pictures that no earlier round of this reader used (not all_random, not ilk_ilkeler_dev).
Expected on these: 45% of the doubted captions faulty; better : worse 2 : 1.
**Adopt only if** better >= 2 x worse, mean score difference above 0 with its interval, absent objects not more. **Otherwise** nothing changes and the limit is reported.

## Round 4 (10:33, before the scores): the matcher as second witness for number edits
Earlier: boxes find wrong numbers (AUROC .92) but editing spoiled as much as it repaired (22 better / 26 worse; "only upward" 32 / 10). Those 106 edits have blind verdicts. Question: does "the new sentence fits better than the old one" (minimal pair) keep the good edits? Expected: among the edits the matcher agrees with, better : worse >= 3 : 1. Below 2 : 1: numbers are dropped for good.
Chosen on census at 10:36: 'max every' for the one question; the number slot alone as the only part that looked precise (9 of its top 10 faulty). Now the 200 random captions are read once.

## Round 5 (10:47; round 4 is read: 41/7 where the matcher agrees, 12/29 where not)
Rule for unseen captions: the word eye's odds propose the other number (> 0, the natural zero), the matcher must prefer the new sentence (> 0). No threshold is tuned. cocodev LCR captions, pictures not in all_random, blind Astra. Adopt only if better >= 2 x worse, interval of the score difference above 0, absent objects not more. The exam is new pictures; proposer and rule were shaped on cocofit.
Added 10:50, before any label: number_rule.py check gave word eye > 0: 26/0, <= 0: 18/33 (101 pictures, edits already proposed by boxes, so not the word eye alone). All proposals go on the sheets. Primary reading: proposals the matcher confirms. Second: all proposals (no new model); it may be taken instead only if it meets the same bar by itself.

Change before any label: the user paused Astra entirely. The judge of round 3 and round 5 is a blind Claude reader instead; the conditions stay the same.
