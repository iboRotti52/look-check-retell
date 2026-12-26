# Expectation, written 25 Dec 2026 before looking at a picture or a stored record
1. Surviving errors: most were NEVER ASKED (thing outside the 80 objects, count, attribute, verb the eye has no question for). I expect >= 60 %, asked-and-believed <= 25 %, failed repairs <= 5 %, judge wrong ~10 %.
2. Spoiled captions: most come from FALSE DOUBT on a true word (verb step more than object step), then a repair that changes more than the doubted word.
3. A single simple change that removes the surviving errors does not exist; a change that halves the spoiled captions may (stricter doubt for verbs or smaller edits).
Drop a proposed change if, on captions I did not read while inventing it, it loses more better-judged captions than twice the worse ones it saves, or if it touches < 1 % of captions.
Split: ideas come from the judged losses in final_beam / final_git / final_flickr of ODD sheet numbers' images and all_random; the check uses the others and older judgings (verb_fit, verb_dev, sys2_fit...).

# Written after reading the 38 surviving and 47 spoiled captions, before computing any rule
Seen: 32 of the 47 spoiled captions come from the verb step. Reasons I see: (i) the "rival" does not exclude the doubted verb (playing drums / holding, playing with / holding, looking / holding), (ii) the new sentence loses an object that Check believes (frisbee, racket, toothbrush, horse, dog, skateboard), (iii) the rival is true of somebody else in the picture.
Rules (verb step only, nothing else changes; a dropped repair leaves the draft):
- A "generic": play and look are never doubted (they exclude nothing).
- B "keep": a repair must still name every COCO object of the draft that Check believes.
- AB both.
Data. Invented on: losses of final_beam, final_git, final_flickr (seen). UNSEEN test: verb_fit (cocofit, arm tell, beam and others), whose captions and labels I have not opened. Reported too: verb_dev, final_* as seen data.
Adopt a rule only if on verb_fit the dropped repairs have worse >= better (they were not worth making), and over all sets the net (better - worse) of the system does not fall. Expectation: B passes, A passes weakly; together they remove about 40 % of the verb step's losses and at most 25 % of its gains.
Surviving errors, second idea ("silent object"): a noun outside the 80 is doubted when Check strongly believes an object the caption does not name (umbrellas called flags, a kite called a flag). Test on output/judge/things (360 judged claims, not opened): AUROC must reach 0.70, else dropped. Expectation: 0.60, dropped.
Third idea ("repetition"): X and X, loops; repaired by the best own caption that passes Check. Drop if < 1 % of captions.
Fourth idea ("doubt without a rival"): verb belief < 0.05 and no believed rival -> own caption. Drop if < 0.5 % of captions.

# After the first count of A, B, AB (verb_rules.json), before computing D and E
A: unseen 9 better / 11 worse dropped, B 3/4, AB 12/13. Gate as written passed, but mean change of the dropped is 0.0: half the losses vanish at no measurable gain in score.
- D "symmetry": the rival must already be a word people use here (used >= USE = 0.1); the doubted verb must then NOT be one (used < 0.1). Same constant, no new number. Expectation: drops 30 % of the repairs, worse > better among them on verb_fit; no eye for Flickr8k validation is stored on the Mac, so only COCO.
- E "own opinion": the captioner itself finds the new sentence no less probable than the draft (stored lp). Expectation: no use.
Same gate; between rules that pass, the one with the largest (worse - better) on verb_fit; ties: the simplest.

# Results so far and the last exam, written before any label of it exists
Silent object: AUROC 0.47 on the 354 judged claims -> dropped. D (symmetry): unseen 6/10, but git 6 better / 0 worse dropped, net falls -> dropped. E: no use -> dropped. B: 3/4 unseen, too few.
Repetition: "X and X" in ~0.9 % of the finished captions of our captioner and of GIT, in 3 of 15,005 human captions -> `once.py` deletes the second mention (text only). My own limit of 1 % is met only just or not at all; I go on because it costs nothing and cannot remove an object.
Exam kalan_hata_1 (Astra, blind, one tag): (1) every finished caption that once.py changes, all captioners; (2) every action repair of play/look that no judge has seen (n1, n2, BLIP-2, BLIP-large, ViT-GPT2), without the images I looked at; (3) as a comparison 45 random other unjudged action repairs of the same stems.
Adopt once.py if better >= 5 x worse and worse <= 5 %. Expectation: 80 % better, 0-2 worse.
Adopt A (never doubt play/look) only if verb_fit + this exam together have worse > better AND mean change <= 0. Expectation: undecided; about 50 % chance.
