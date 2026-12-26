# Is there one question for everything Check never asked? (agent "sorulmayan", 25 Dec 2026)
All labels are from AI readers. Expectations, written before each score: BEKLENTI.md (rounds 1-5).

## Answer
**No single question works for all of them.** The best general one catches 5 of the 26 never-asked faults and 0 of the 8 numbers.
**Numbers are the exception:** the word eye, already in the system, tells good number edits from bad ones. One blind round decides (sheets ready). No GPU training is proposed.

## Precision needed (need.py)
A rewrite makes a right caption better/worse in 21/35 %, a wrong one in 78/4 %. 2 : 1 needs a precision of .41 (.44-.67 with random rewrites); the base rate is .19. The same verdicts define "right" and "wrong", so .41 is optimistic.

## General questions, 200 random COCO captions after LCR, 38 faulty (read.json, pairs_random.json, caught.json)
| question | AUROC | faulty among the most doubted |
|---|---|---|
| BLIP-ITM, whole caption | .48 [.38; .58] (Flickr8k .48) | 3 of 20 |
| ITM against 5 own captions | .50 | 5 of 20 |
| ITM, nearest alternative in any slot | .59 [.49; .69] | 4 of 20 |
| five human captions as a bag of words | .59 | 3 of 20 |
| word eye, stored score | .66 | 9 of 20 |
| whole-caption reader, 6 inputs (reader.json) | .71 [.62; .81] | 9 of 19, .47 [.25; .71] |
The nearest alternative is often just as true. More verdicts hardly help the reader (.800 at 1,375, .803 at 2,759; curve.json). It missed my bar (.50 and .75).

## Numbers
- Finding a wrong number, word eye (plural.py, prints only): AUROC .91 exam.json, .82 census, .87 random 200. No expectation was written for this test.
- **Telling good edits from bad ones** (105 of 106 stored blind-judged edits proposed by boxes; number_check.json). Matcher prefers the new sentence: 41 better / 7 worse; it does not: 12 / 29. My condition was 3 : 1.
- One edit per picture (101; number_rule.py check): word eye above 0: **26 / 0**, below: 18 / 33. Matcher: 39/7, 11/28.
- These edits had already passed the boxes; the word eye as sole proposer is untested. That is what the round below tests.

## Next: a blind Claude judge (Astra is paused by the user and must not be called)
The judge reads explore/learned/JUDGE.md and only the pictures in the sheets folder, never key.json or texts, and writes labels.json beside the sheets folder.
1. output/judge/sorulmayan_number (111 pictures, 28 sheets; the matcher confirms 73, tmp/number_texts.json), first. Then `.venv/bin/python explore/dalga2/sorulmayan/read_number.py`
2. output/judge/sorulmayan_reader (82 pictures, 21 sheets), optional. Then `.venv/bin/python explore/learned/judge_distinct.py score sorulmayan_reader`
Take either only if better >= 2 x worse, interval above 0, absent objects not more. For numbers read "confirmed" (matcher agrees) first; "all" needs no new model and may be taken if it passes by itself. For the reader read "reader vs LCR".
Then number_rule.edits() goes last in lcr_rows.py; "confirmed" would also need BLIP-ITM in the exam run. No patch is written.

## What could be wrong
- The 200 random captions were read several times here, and I had seen their faults before starting. The reader was pursued after its result on them.
- Number edits break some sentences ("two men is standing").
- The reader's repairs lose detail (12.9 -> 9.0 words in the free arm "short"; the arm "reader" keeps 80 %).
- cocodev only; Flickr8k is untested for numbers. BLIP-ITM's training list shares no picture with cocofit/cocodev (scripts/55_coco_chair.py).
