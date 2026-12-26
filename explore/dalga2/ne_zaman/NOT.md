# Knowing when: what limits it, and how far we are (agent "ne_zaman", 25 Dec 2026)
All judges are AI. Expectations and rules, written before each step: BEKLENTI.md.

## Answer
**Change nothing in the system for this.** The one approach I tried (a gate that compares the two captions) missed its written condition: every cocodev image, +.18 [-.05; .41], 28 better / 23 worse. No fresh sheet was made.
**What limits us is the signals, not the judges and not the number of verdicts.** The stored signals see wrong objects and actions; they do not see wrong numbers, and numbers are 12 of the 38 faults left.
**The bar of the first wave (AUROC .75) was not the right one.** A repair by "say" pays from a precision of about .1-.3; the old detector has .42-.45 among the 10-20 % most doubted. By calculation that moves faulty random captions from 19 % to 14.5-17.3 %. This was not judged.

## 1. What limits it
| Suspect | Number | Verdict |
|---|---|---|
| Noise of the judges (judges.py) | kappa on the same caption: Claude twice .87, Astra twice .81, Astra/Claude .78 [.72; .84], 1-5 score against the fault form .64 [.51; .74] | Best possible AUROC .95 [.92; .98] in the worst of these; not the limit |
| Too few verdicts (limits.py) | random captions, logistic: 120 pictures .720, 250 .716, 500 .728, all 793 .735 | Flat; more verdicts for these 13 signals buy almost nothing |
| Selection (effect.py) | changed cocodev captions .826, the 200 random ones .735 [.65; .82] | Real, and it is a matter of kinds: 59 % of the faults in changed captions are absent objects (AUROC .89), the others reach .73 |
| Signals | random captions by kind: object .83, action .86, count .59; attribute and broken have 4 cases each | **The limit.** Without the 12 count faults: .80 [.72; .88] |

- The interval [.65; .82] holds both .74 and .75: with 38 faulty captions the old bar could not be decided.
- Agent "sorulmayan" finds the same from another side (its read.json, still in work): a matcher asked about the whole caption is at chance (.48-.50), but .89 for a number against its nearest alternative.

## 2. How precise must it be? (price.py; faulty or clean taken from another round than the gain)
| "say" against LCR's caption | faulty: gain a | clean: loss b | needed precision b/(a+b) |
|---|---|---|---|
| cocodev | +1.47, 11/0 of 15 | .43, 8/16 of 35 | .23 [.01; .41] |
| cocofit + cocodev | +1.56, 26/0 of 34 | .06, 24/23 of 70 | .04 [.00; .19] |
- "34 to 1" survives an independent reading: 26 to 0. It was not regression to the mean.
- For fewer faulty captions, not points: from about .12 (both) to .30 (cocodev).
- Twice as many better as worse (the house bar) is not certain at a precision of .42: calculated 1.7 to 1 with the cocodev rates, 2.7 to 1 with both rounds.

## 3. What it would change in 200 random captions (effect.py; calculated, not judged)
| flagged | precision | faults reached | faulty captions after, cocodev rates / both rounds |
|---|---|---|---|
| none | - | - | 19.0 % |
| 10 % | .45 | 24 % | 18.0 / 16.6 % |
| 20 % | .42 | 45 % | 17.3 / 14.5 % |
| all | .19 | 100 % | 26.3 / 13.6 % |
| perfect detector | 1 | 100 % | 10.1 / 6.7 % |

So even perfect knowledge of "when" leaves 7-10 %: "say" repairs only 47-65 % of the faulty ones.

## 4. The approach: is the other caption better, and by how much? (pairs.py)
Ridge on 16,412 ordered pairs of captions of one picture; 10-fold by picture, strength chosen inside; change if the predicted gain is above 0.
| round, "say" against LCR | always | with the gate | gate minus always |
|---|---|---|---|
| cocofit, every image | 48/20, +.52 | 44/14, +.56 | +.04 [-.03; .12] |
| **cocodev, every image (the test)** | 33/29, +.13 | **28/23, +.18 [-.05; .41]: failed** | +.05 [-.05; .16] |
| cocodev, doubted images | 41/25, +.29 | 35/12, +.42 [.19; .65] | +.12 [.02; .24] |

- All three together, five divisions of the folds: +.06, interval about [-.01; .13]. Not settled.
- My reason for it was partly wrong. I compared 84 % inside a picture with 74 % on random captions; on the same changed captions the plain detector has .83, so comparing gains little there.

## 5. What to run: one free test, no extra judging
The gate is frozen for the 76 Flickr8k captions that wait for Astra; no labels existed (gate_flickr.json: yes to 58, no to 18). After `bash explore/learned/astra_judge.sh ilk_ilkeler_flickr`:

    .venv/bin/python explore/dalga2/ne_zaman/gate_flickr.py read

"say" is decided by its own written condition, not by this. The gate is worth a further look only if the 18 refused ones have more worse than better AND gate minus always is above 0. With 18 captions this is a direction, not proof; I would not put the gate into the frozen system on it.

## 6. What a useful detector would take
1. A signal for numbers (boxes AUROC .92 on stated numbers, or the minimal pair of "sorulmayan"). Seeing them as well as the rest would bring about .80.
2. Verdicts on RANDOM captions, not on changed ones. 38 faulty captions cannot tell .74 from .80; some 1,000 random captions (about 190 faulty) would narrow the interval to about +-.04.
3. 50 own captions for every flagged image (GPU), then one blind round on fresh random captions.
Not for Saturday.

## What could be wrong
- The 200 random captions and the "say" rounds were read before me; part 3 uses them again.
- Repair and damage rates come from 15-34 faulty and 35-70 clean captions, on images with stored pools, which are harder than average. Cocofit and cocodev disagree about the damage; this decides the sign of "say on everything".
- Agreement was measured on mostly changed captions, with obvious faults. On random ones it may be lower: another reader found 6 of the 38 faults arguable (genel/kalan_hata). Two AI judges can also share the same mistake.
- "Faulty" means score <= 3, which includes "vague".
- The count signal here is weak by construction (word use); .59 is not the limit of what a picture shows.
- +-.04 in part 6 is scaled from today's interval, not simulated.
- The Flickr gate leaves out the third eye (never run there); on COCO that costs nothing (106/52 against 104/49).
