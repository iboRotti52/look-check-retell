# Starting over (agent "bastan"), written 25 Dec 10:20 before any number of mine
**Outsider's design, "one question".** For every word the captioner wrote: *would a person say this of this picture?* One eye, taught only by human captions (the word eye with its ?verb outputs), no boxes, no 80-object list as teacher. A word is doubted when the answer is no: a non-word nobody says, an object, an action. Then Retell: the captioner speaks 50 times; take the sentence that people would most likely say among those in which nothing is doubted. Look: where the doubted word came from (record, not repair).
Removed against the present system: object eye as a second model, rewrite with a crop, cut, order of repairs, spelling continuation, continuation after the rival verb.

**Q1. One eye instead of two?** AUROC of the word eye on the object claims of eye_curve.py (cocofit beam to fit scale/offset; cocodev beam + GIT to read), against the object eye's .993. Silence is not absence, so I expect .97-.98.
  Continue with one eye only if dev AUROC >= .975 (= the level of 4,000 labelled pictures) and U (objects only) not more than 0.5 below the object eye's.
**Q2. One repair instead of four?** The same doubts, but every repair = own sentence chosen by "say". U on cocodev against LCR; expectation: equal (interval includes 0) for objects; for actions the judge once found own 39/27 against tell 50/18, so here a loss is possible. Counted as "just as well" if U minus LCR >= -0.5 at the lower end of the interval AND a blind judge finds worse - better <= 10 % of the judged captions (Astra, prepared here, run by the main session). If the judge says worse beyond that: the steps earn their place.
**Q3. Third jump: "of the people who speak of this matter, how many say your word?"** (what made the verbs work) for numbers too. AUROC on the stored number claims (exam.json, cocofit). Worth going on only if >= .85 (boxes gave .92, humans .93); the 200 random captions are then read once.
cocodev has been read many times; Q2's rule "say" was already seen there on doubted objects (41/25/40).

## 10:30, after Q1 and Q3, before any caption of the simple system was scored
Q1 AUROC: .968 beam, .966 GIT: **under my bar (.975)**, so the word eye does not replace the object eye as a detector. But its doubts are as clean: beam 70 doubts, 60 wrong (object eye 91, 73). U counts right minus wrong removals, so U may be nearly equal. I still compute the U of the one-eye system because it answers a question of the report (is the gain only the teacher = the metric's boxes?), as a row, not as a replacement. Expected U 0.3-0.8 lower.
Q3 numbers: .856 on the exam (15 wrong), but .75 on the 200 random captions (7 wrong): under .85 there, dropped. Asking by share of speakers instead of plain share adds nothing on the exam (.856 / .854).

## 10:33, after the scores of Q2 (simple.json), before any judging
Simple system "one": beam U 6.25 against 5.25 (+1.0 [0.3; 1.8]), GIT 4.15 against 3.95 (+0.2 [-0.4; 0.85]); CIDEr +.010 / -.003. The metric condition of Q2 holds. CIDEr and U have both misled us, so the judge decides.
**Judge (Astra, blind, one round, tag bastan_one):** 120 captions = 40 random ones per kind of doubt (word, object, action; beam and GIT mixed) out of all captions on which "one" and LCR differ; arms B0 / LCR / one. Reading: mean of one - LCR, kinds weighted by how often they occur.
**Take "one" only if** weighted worse - better <= 10 % of the judged captions, absent objects not more than LCR's, and in no kind worse > 2 x better. If one kind fails: that kind keeps its present repair, the others are simplified. Expectation: object better, word equal, action worse or equal (own captions lost to "say the rival and go on" on cocofit, 39/27 against 50/18, but there the captioner chose, not the eye).
**Control before the judge:** the same repair on images that nobody doubted. U and CIDEr also pay for a choice that names more things; what the doubt adds is the difference.

## 10:40, before the sheets: two corrections of the plan
1. once.py (69/0/3) is a text step of every row; "one" gets it too, so it no longer differs from LCR there (32 captions).
2. Look stays in the system, so the candidate for adoption is **one_look**: Look's rewrite is the 51st candidate and is judged by the same rule. "one" (without it) is printed too. The conditions above are read on one_look; "one" only tells whether Look's candidate matters.
Control seen: the same repair on undoubted images gives U per 100 changed +12.9 (beam) / -2.9 (GIT), CIDEr up / down; on doubted ones about +67 / +72. So the doubt carries the gain, not the choice. But the +1.0 over LCR on beam is recall: wrong objects removed 71 against 70, right ones added 90 against 66, wrong ones added 3 against 0.
