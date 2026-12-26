# Knowing when: written BEFORE any computation (agent "ne_zaman", 25 Dec 2026)
Read so far: notes and scripts of the first wave, the list of judging rounds. No own number yet.

## Part 1, diagnosis (describes, decides nothing alone)
1. **Judges.** All captions of the same picture judged in two rounds: same judge twice, Claude against Astra, 1-5 score (<=3) against the fault form. Kappa, and the AUROC of one judge's score for the other's verdict. Ceiling: with two independent readings, cov(y1, y2) = Var(p); a detector that knew p exactly would have the AUROC of that p. Expectation: kappa .6-.8, ceiling .90-.95. So noise explains a small part of the distance from .74.
2. **Number of verdicts.** Learning curve by picture. Expectation: flat after ~1,000 verdicts with the 13 signals.
3. **Selection.** Same detector inside the rounds of changed captions and on random ones (all_random). Expectation: the .80 on all verdicts falls to about .74 because object faults are over-represented there; in random captions object faults are already repaired.
4. **Signals, by kind of fault.** Expectation: object and broken seen, count and attribute near .6.
5. **Price of a mistake.** Gain a of "say" on faulty captions, loss b on clean ones; needed precision = b / (a + b), as in eye_law.py. To avoid regression to the mean, faulty/clean must come from ANOTHER reading than the one that gives the gain. Expectation: a +1.0 (not +1.8), b -.2, so the needed precision is under .3: lower than people think, and AUROC >= .75 was the wrong bar.

## Part 2, one approach
Chosen after part 1 and written here before it is computed.
Judged by nested cross-validation by picture; the 200 random captions are the target population. They were already read once by ilk_ilkeler (.74), so I say so.

## Stopping rule
- A detector counts as better only if its AUROC on random captions beats the existing 13 signals in a paired bootstrap by picture (interval above 0).
- "Useful" means: the lower end of the interval of precision among flagged captions is above the needed precision of point 5.
- One approach, one read. If it fails, the note says how far away we are and what it takes.

## After part 1 (tmp/judges.txt, price.txt, limits.txt), 10:25, BEFORE any number of part 2
- Judges: kappa .78-.87, ceiling >= .95. Verdicts: the curve is flat from ~100 pictures. Signals: object .83, action .86, count .59. Needed precision: .04-.23 on cocodev/cocofit, not above the base rate of 19 % by much; the old detector has 43-47 % among the 20-40 most doubted. **So "when" was asked with too hard a bar, and as the wrong question:** inside one picture the faulty caption gets the higher doubt in 84 % of the pairs, over different pictures in 74 %.
- **The approach: do not ask "is this caption wrong?", ask "is the other one better, and by how much?"** Ridge regression of the judge's point difference on the difference of the 13 signals and on the signals of the present caption; taught by all pairs of captions of one picture judged in one round (both orders). Change when the predicted gain is above 0. No threshold is fitted; the ridge strength is chosen in an inner loop by picture.
- Read: 10-fold by picture over ALL rounds (a held-out picture leaves every round). Rows: always "say"; doubt of LCR's caption alone (old question); the pair (new question).
- **Works if** on the cocodev round over every image (ilk_ilkeler_dev, where always "say" failed with +.13 [-.13; .39]) the gain per picture has an interval above 0 AND it is at least as high as always "say" on the cocofit round. That round was read twice before me: so the last word belongs to a fresh round.
- **Fresh round if it works:** random cocodev images that no round has used and that Check does not doubt; LCR's caption, 50 own captions drawn on the Mac (one lock, <= 5 minutes), "say" with the pair gate; sheets for Astra, at most 120 changed images. Condition for taking it: better >= 2 x worse, interval of the mean above 0, absent + broken not more. Expected: 15-25 % of the captions change, about 45/20.
- If it does not work: no sheet, the note says how far away.

## Result of part 2 by the written condition (tmp/pairs.txt), 10:35
cocodev, every image: +.18 [-.05; .41], 28/23. **Failed** (needed an interval above 0). No fresh round is drawn. The row "gain > .5" (+.20 [.04; .39]) was not the written rule and does not count.
Seen beside it, not asked for: on the DOUBTED round (the "say" that waits for its Flickr8k decision) the same gate makes 41/25 into 35/12, +.123 [.02; .24] against always "say". One of three rounds, so exploratory. A free test exists: the 76 Flickr8k captions are not labelled yet. If the signals exist for those pictures, I freeze the gate now and write down its choice before Astra reads them.
