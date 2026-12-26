# Expectations, written before any own number (agent "gecmis", 25 Dec 2026, morning)
Read so far: protocol, notes of the first wave, stored result files by name. No own computation yet.

What I expect of the review: most drops hold, because they were settled by a judge. Two kinds may not hold:
(1) ideas dropped for a reason that belongs to COCO (VQA witness: "it saw COCO val in training") although Flickr8k is now the core;
(2) ideas dropped for low coverage (number "two", 15/2; third eye, 13/5), although once.py was later taken with a coverage of 0.8 %.

## Re-test A: the VQA witness on Flickr8k, for things that the 80-object eye cannot ask about
Stored answers of 14 Nov (A_B_look4_vlm.json, A_validation_look4_vlm.json); labels: Astra's blind reading of 159 half-B pictures (flickr_check_things). Nothing is fitted; the stored question "is there <word> in the picture?" and P(yes) < .5, no search.
Expect: AUROC about .75-.80 on non-person things. Bar (the one that the Flickr8k eye has to pass): AUROC >= .80 AND at least half of the doubted claims really absent.
Stop: if one of the two fails, no repair and no judge sheet; it stays dropped, now with the right reason.

## Re-test B: "two" -> "three/several" from the boxes, on cocodev (fresh pictures for this rule)
Same model and rule as explore/roots/eylem_sayi/number.py, trained on all of cocofit, K as in the judged sample, only stated "two" and only upward; applied to the FINAL captions of the present system.
Expect: about 1-1.5 % of the captions, better : worse about 3 : 1 before a blind judge (the 15/2 was a subgroup chosen afterwards and will shrink).
Bar: better >= 3 x worse (the old written bar), interval of the score difference > 0, broken not up. The judge is run by the main session after 14:22.
Stop: fewer than 15 changed captions on beam + GIT: no sheet, too few to decide.

If another agent of this wave already does one of these, I leave that one to it.

## After A and B, before anything else was computed (10:15)
A: AUROC .803 on all things, but .793 on those outside the 80, and only 2 of 13 absent ones are doubted at < .5 (2 false). The claim was about outside things: bar missed. Stays dropped.
B: 15 captions at K = 3 on 11 pictures (6 of 2,000 ours, 9 of 2,000 GIT). Expectation 1-1.5 % was wrong: .3 %. Formally not under the stop of 15, but far too small for random captions. No recommendation for the system.
Neither is therefore "the best". Reading the record again, one idea was dropped by a reason that was not applied to others: **the third eye (LVIS)** passed its written exam (AUROC .862, 15 of the lowest 20 wrong) and was dropped for reach (1 %) without one repaired sentence being judged; six hours later once.py was taken with .8 %.

## Re-test C: the third eye, first look at repaired sentences
Code and gates of 25 Dec 02:16-02:21 unchanged (thing_system.py, belief < .5, arms cut / go / own, all three eyes verify); captions: the present final ones of cocodev (ours and GIT), which this eye has never been read on. If more than 5 minutes of captioner on the Mac are needed, only a random part.
Expect: 1-1.5 % doubted, two thirds of the doubts right, "own" or "go" better than "cut".
Gate (registered then): better >= 2 x worse against the caption as it stands, interval > 0, absent objects not up; ours and GIT together. Order cut > go > own at equality. Judge: Astra, main session, all changed captions.
Stop: fewer than 20 repaired captions on ours + GIT: too few, then only the count is reported.

## Re-test D: the sentence-picture similarity (SigLIP 2) that was dropped on CIDEr alone (24 Dec 23:25)
Stored scores of cocofit candidates against stored blind verdicts: when the judge preferred one of two captions of a picture, does the higher similarity say so? Rivals on the same pairs: the captioner's log probability, the word eye's "say" where it can be computed.
Expect: about 60 % agreement, captioner about 55 %. It deserves a round as a choice rule only if agreement >= 65 % with the interval above 55 %, and above the captioner's by an interval > 0. Otherwise the drop stands, now on a proper measure.
Not independent: the judged pairs were chosen by other rules.

## First result of D and what is registered on it (10:18; before pairs.py, before any cocodev similarity)
C: 33 doubted captions in 4,000 (ours 22 of 2,000 = 1.1 %, GIT 11 = .55 %). As expected for ours. NOT a failed gate: I put it behind D because the Mac's model time is short and its ceiling is about .7 % of the captions; no repaired sentence has been judged yet.
D: SigLIP 2 agrees with the judge on 76 % [72; 80] of 644 unequal cocofit pairs, the captioner on 53 %. The written bar is passed. But these pairs often contain an absent object, which Check already sees. So:
D2 (pairs.py, cocofit): only pairs in which Check believes both captions. It must still be >= 65 % with the lower end above 55 %, and add to "say" (say + w x similarity better than say alone, interval of the difference > 0).
D3 (sim.py, cocodev, new scores on the Mac): the same reading once on cocodev verdicts, no re-tuning. Expect 65-70 %.
D4 (random captions, the real question): on the 200 random captions, does similarity say WHICH caption is faulty? Signal fixed now: similarity of the final caption minus the mean similarity of the captioner's own other captions of the picture (beam, s1, s2, n1, n2; stored). Expect AUROC .65-.70 alone. Useful for "when" only if it adds to the 13 stored signals (.74): AUROC of the sum of standardised scores above the old one with interval > 0, or >= 10 of the 20 most doubted faulty.
If D2 or D3 fails: the drop stands. If D3 holds: texts for a judge round on cocodev's doubted pictures, choice among believed candidates by similarity with say, against LCR and say.

## Re-test E: the threshold .5, "kept" on 24 Dec 17:27 with the OLD gate (10:26)
Seen before this was written: side.py, claim counts on cocodev by belief band against COCO's labels: .5-.636: ours 9 wrong / 7 right, GIT 13 / 9; .636-.8: 10/18 and 7/19. NOT seen: any repaired caption, any cocofit count of this band, any judge.
The threshold is not searched: it is a / (a + b) of eye_law_parameters.json (gain of a right doubt, price of a wrong one, cocofit). With 1.356 and .775 that is .636. On 24 Dec the same formula was tried with the old gate and gave nothing (+.01 on cocofit, -.10 on cocodev); that gate's beliefs were rough, this eye's are not.
Expect: cocofit band about half wrong; U of the added repairs + (about +.2 to +.4); judge about 2 : 1.
Go on to a sheet only if on cocofit (beam) at least 40 % of the band is wrong. (36 % is break-even by the law.)
Gate for the judge (house bar): better >= 2 x worse against the present caption, interval > 0, absent objects not up; ours and GIT together. Reach: about 1 % of the captions, so at best .5 points of the 19 %.
E, cocofit beam read (band.json, 10:29): the band .5-.636 has 15 wrong / 8 right (65 %; needed 40 %), .636-.8 has 9 / 25. Go on. Repairs are made by the present system's own code (Look's rewrite, cut, 50 captions, second Check at .5, the doubted word counted as disbelieved); nothing else changes.

## Re-test F: "at most one repair per caption" (10:33; seen: only the counts in side.json; no new caption seen)
Kept since 24 Dec because "no picture had two suspect claims" (RETROSPECTIVE.md) - with the old gate, objects only. Today 10 of our 87 and 11 of GIT's 77 object repairs end in a caption with a verb that our own action Check disbelieves (?verb < .2), and the action step never looks at them.
Rule: the same order of candidates, but a candidate must also have every ?verb >= .2 (the floor that "say" already uses); if none passes, the present choice stays. Stored candidates, CPU.
Expect: about 20 changed captions, 2 : 1 for the change. Gate: the house bar, all changed captions, ours and GIT. If "say" is taken, F is contained in it and is dropped as a separate change.
Together with E and C one sheet each; I do not judge my own captions.

## State before any sheet is judged (10:39)
E: 37 captions changed (ours 16, GIT 21); COCO labels: doubt right in 21 of 37; U +.30 [-.15; .75] and +.40 [-.20; 1.00]. Six pairs have stored verdicts: 2 / 2 / 2. No conclusion before the judge.
F: 21 captions; 17 pairs have stored blind verdicts from earlier rounds: 12 better / 3 worse / 2 equal.
Reading order fixed now: F first (gate: better >= 2 x worse, interval by picture > 0, absent not up). E: same gate. C: same gate, arm order cut > go > own. If all three fail nothing changes.
F on Flickr8k validation (10:42, nothing seen): same rule, stored candidates and the word eye's stored values of the doubted pictures (output/reh_exam). The eye learned COCO people's words, so a weaker effect is possible. All changed captions go into the same sheet round (tag gecmis_fiil_flickr); the gate is read on cocodev + Flickr8k together, and Flickr8k alone must not be worse than better.
