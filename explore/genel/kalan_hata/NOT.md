# What survives, what we spoil, and the one change worth making (25 Dec 2026)
**Answer.** The surviving errors have no common cause that a simple change removes: 26 of 38 were never asked about, spread over numbers (8), things outside the 80 objects (9), verbs without a question (4), language (3), attributes and relations (2). One small part has a clean repair: **the captioner says the same thing twice** ("a pizza with mushrooms and mushrooms on it"). Deleting the second mention won **69 better, 0 worse, 3 equal** in a blind exam. I would add it as the last step. It touches about 0.9 % of the captions, so the 19 % would fall to about 18.5 % (1 of the 38), not more.
The spoiled captions do have a main cause: 32 of 47 come from the action step, 24 of those from doubting a true verb. The rule I built against it did **not** pass on unseen captions, so I propose no change there.

## Causes (causes.json; one reader, Claude, picture and stored record side by side)
| 38 surviving errors (all_random) | n | | 47 spoiled captions (final_beam, final_git, final_flickr) | n |
|---|---|---|---|---|
| never asked | 26 | | true verb doubted, the "rival" is just another true description (playing the drums / holding) | 19 |
| asked and believed | 4 | | true verb doubted, the rival belongs to somebody else (elephants stand, people ride) | 5 |
| doubted, no believed rival, so no repair | 1 | | fair doubt, but the new sentence is wrong or poorer elsewhere (6 verb, 6 object, 4 word step) | 16 |
| our repair was wrong | 1 | | true object doubted because the word means something else (street light, pitcher, trolley, cable car) | 4 |
| judge wrong or arguable | 6 | | real word called none (triathlon) 1; judge arguable 2 | 3 |

By step: action 32, object 10, word 5.

## Tried, with the rule written first (BEKLENTI.md)
| Idea | Result | Decision |
|---|---|---|
| **Say it once** (once.py, text only) | blind (Astra): 69/0/3, score +1.78 [1.61; 1.94], broken 68 -> 4; our captioner alone 33/0/2. Human captions touched: 3 of 15,005. cocodev: 16 of 2,000 captions, U 5.25 = 5.25, CHAIR_i 1.682 -> 1.684, CIDEr 1.0529 -> 1.0539, gain [0.0002; 0.0020] (exam_result.json, scores.json) | **add** |
| Never doubt play / look | unseen repairs 19 better / 17 worse, mean +0.12 [-0.41; 0.62]; all other action repairs 92/21, +0.75 [0.55; 0.94] | failed its gate, drop |
| A repair must keep every believed object | unseen: would drop 3 better, 4 worse (verb_rules.json) | too few to decide |
| Doubt a verb only if nobody would write it (used < 0.1) | unseen 6/10, but GIT 6/0 the wrong way | drop |
| A believed object that the caption does not name betrays a wrong noun (umbrellas called "flags") | AUROC 0.47 on 354 judged nouns | drop |
| Word senses (street light, pitcher ...) | 19 of 1,220 stored doubts | too rare |

## To run (CPU, seconds; no model runs again, all stored captions stay valid)
    bash explore/genel/kalan_hata/apply.sh
It copies once.py and its test to explore/learned and patches lcr_rows.py: every row gets the step, the new row LCR@twice is the system without it. Tested in a scratch copy of the tree: 6 tests pass, `exam.frozen_files()` lists once.py by itself (the freeze itself was not run), and `pack_final.sh` packs every .py of explore/learned. Do it **before** the freeze.

## What could be wrong
- The rule was shaped on the texts of the same captions that were then judged (the labels were not seen). The three human captions it touches show the real cost: "an empty highway and a highway off ramp".
- If two of the thing really are there ("a horse and a horse"), the second one is lost. The judge never minded in 72 cases. Subjects with a verb ("a cat and a cat play") are left alone.
- CHAIR_i rises by 0.002 because a true object that was counted twice now counts once. No set of objects changes.
- Flickr8k validation: 2 of our 1,000 drafts and 6 of GIT's 1,000 are touched; not judged there. One is a loop of "cheerleaders" that stays broken.
- 19 %, the causes and the exam rest on AI readers; the cause table is one reader's judgement. Six of the 38 "errors" look arguable to me, one is made by our own print: the sheets drop the apostrophe ("farmer s market").
- For the report: the play/look finding is honest evidence of a limit. A verb can be unsaid without being false.
