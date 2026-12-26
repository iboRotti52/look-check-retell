# The past, read again (agent "gecmis", 25 Dec 2026)
All judges are AI. Expectations and stopping rules, each written before its step: BEKLENTI.md.

## Answer
**No dropped idea turns out to be a missed jump. Three small decisions rest on a reason that no longer holds, and one of them already has stored blind verdicts on its side.** Three sheets (106 images) are ready; until they are judged, change nothing.

| | what was decided, and why | why the reason is gone | what I measured now | reach, our 2,000 cocodev captions |
|---|---|---|---|---|
| **F** | at most one repair per caption: "no picture has two suspects" (24 Dec) | true for the old gate only. 10 of our 87 and 11 of GIT's 77 object repairs end in a verb that our own action Check disbelieves | stored verdicts of earlier rounds: **16 better / 5 worse / 3 equal** (cocodev 12/3/2, Flickr8k 4/2/1), +.77 [.17; 1.36] by picture; 12 pairs unread | 10 (.5 %) |
| **E** | doubt at P < .5, "moving it gains nothing" (24 Dec) | tested with the old gate. The law's own threshold a/(a+b) is .636 for this eye | in the band .5-.636 the object is wrong in 15 of 23 (cocofit), 9 of 17 (ours), 13 of 22 (GIT); from .636 to .8 only in 9 of 34, 10 of 28, 7 of 26. U +.30 [-.15; .75] ours, +.40 [-.20; 1.00] GIT. Not judged (6 stored pairs: 2/2/2) | 16 (.8 %) |
| **C** | third eye (LVIS) passed its exam (AUROC .86) and was dropped for a reach of 1 % without one repair being judged | once.py was taken later with .8 % | 33 captions repaired for the first time (ours 22, GIT 11). Not judged | 22 (1.1 %) |

All three together touch about 2.4 % of our captions; at the precision seen so far that is, by my calculation (two repairs of three end clean), **about one point of the 19 % faulty captions at best**. They are worth a judge call, not a delay of the freeze.
F is contained in "say" (same verb floor). If "say" is taken, F needs nothing; if "say" fails on Flickr8k, F is what can be kept from it: in the cocodev round "say" won 12/5 on the 21 captions of F and 29/20 on the other 85.

## What the main session should run (after 14:22, about 28 sheets)
    for t in gecmis_fiil gecmis_esik gecmis_ucuncu; do bash explore/learned/astra_judge.sh $t; done; .venv/bin/python explore/dalga2/gecmis/read.py
Gate for each, fixed before: better >= 2 x worse, interval by picture above 0, absent objects not up. F decides on cocodev + Flickr8k together, and Flickr8k alone must not be worse than better. C: arm order cut > go > own among those that pass.
- F passes and "say" does not: `floor.py` is a drop-in for `lcr_rows.rows` (CPU, stored candidates; reproduces the judged texts exactly; the controls get the same floor). It is not wired into exam.py.
- E passes: `eye_system.pick` and `first` need the threshold .636 for the doubt, and the doubted word must count as disbelieved (raise.py shows how). It changes the GPU step, so the rehearsal must be repeated.
- C passes: the test run needs a third eye, thing_system.py in run_exam.sh and the freeze list. For at most .7 % of the captions I would still leave it out and report it.

## Re-tests that failed
- **A. The VQA witness on Flickr8k.** Dropped on 24 Dec because it had seen COCO's validation pictures; on Flickr8k that reason does not hold. On Astra's 159 half-B pictures: AUROC .80 [.72; .89] on 196 things, but .79 on the 138 outside the 80 objects (bar .80), and at P < .5 it finds 2 of 13 absent ones with 2 false alarms (vqa.json). It stays dropped, with the right reason: it hardly ever says no.
- **B. "two" -> "three / several".** 15/2 on 24 Dec was a subgroup chosen afterwards. On the final cocodev captions it changes 6 of ours and 9 of GIT's, 11 pictures (two_edits.json): .3 %, not the 1-2 % of the old note. Half of the number faults left (4 of 8) are a wrong "two"; the rule reaches one of them. No sheet.
- **D. Similarity of sentence and picture (SigLIP 2), dropped on CIDEr alone.** The measure was wrong, the drop is still right. On 639 unequal cocofit pairs it agrees with the judge in 76 % [72; 80], the captioner in 53 % (432 pairs). But the word eye reaches 78 %, and where Check believes both captions "say" has 77 %, with similarity added 80 %, inside the noise of 90 pairs (pairs.json). One use is left: it needs no COCO training, so it could do the choice in a Flickr8k-only system. The same reading on cocodev and on the 200 random captions was planned and NOT run: the tokenizer of the model is not on this Mac and I did not download it (sim.py is ready).

## Every dropped idea, and whether its reason holds
**Reason holds, settled by a judge or by a direct test.** Single-word replacement with the right name (11/65; judge_chain_fit); tell the right object and go on (23/42); swap the verb (35/36, 33 broken); CEM+ as main writer (21/54); "say" on every image (33/29); order "one pool" (20/32 against Look first, but see below); LCR2 (14/14/6); A+B retelling (66/60); S-bel, S-share (59 of 74 captions worse); paired evidence training (9.6 points, 25 needed); numbers in every direction (22/26); colour step; Look in four jobs; words outside COCO by crop (78/58, p = .10); whole-caption detector (.74).
**Reason was the weak Check, and the trained eye has already made the idea unnecessary or taken it in.** Objects outside the November list and people (closed "for good" on 24 Dec 17:05, now asked by the eye); rival margin; T+ labels; SigLIP and VQA as gate witnesses; thresholds per class; more draws for the share; the stacked learned Check; second look with an enlarged crop; graded obedience and veto (both were guards against false alarms); keep the believed objects (now in the second Check).
**Reason was the weak Check, and the idea is open again.** Threshold (E). One repair per caption (F).
**Dropped for reach, or on too few cases.** Third eye (C), "two" (B), word senses (19 of 1,220 doubts), a repair must keep every believed object (3/4).
**Dropped on a measure that misleads.** Sentence similarity: CIDEr (D). The two graded executors (CEM+ against the untrained writer) were chosen on U; the judge later agreed (21/54), so nothing changes. Dividing out the captioner's habit (prior.py): CIDEr +.041 but built with COCO word counts; never judged, replaced by "say".
**Never tried, for lack of time.** The better word vectors in the captioner (CIDEr +.021 [-.001; .045], broken 7 -> 2 of 300): it would renew every draft; spelling.py does the same job.

## Parts of the present system that stand on an old reason
1. Threshold .5 and one repair per caption: above.
2. **The enlarged crop** in Look's rewrite. With the old gate "Look's place" beat another place; later the judge preferred the same rewrite WITHOUT any crop 52/34 (words outside the 80, look_words_result.json), and U is the same (5.20 without Look, 5.25 with). It is kept because Look is to stay; say it that way.
3. **The fixed order** rests on 11/5 for our captioner; over all sources the judge leaned the other way twice (20/32, and 31/47 for the bare pool).
4. **Half B is kept from the captioner** (it learned from 3,000 of 6,000 pictures) to calibrate the old Check and to train Retell. Neither is in the system now. A captioner trained on all 6,000 is the honest first thing to do after the course; before the freeze it would invalidate every stored caption.
5. 50 captions were chosen to steady the "share" signal, which is gone; they now serve as the pool. Harmless.

## For the report (do not forget)
Positive: Check exchanged under a fixed writer; the gain rule's sign holds once more with the new eye (band .5-.636 wrong in 37 of 62, .636-.8 in 26 of 88: cocofit, ours, GIT); the only human labels outside COCO: on Zeynep's cards the eye marks 8 wrong and 2 right words, the old gate 11 and 2, so "better everywhere" may not be written.
Negative: four measures misled us and each time the judge corrected it: CHAIR (S-bel: down, but the captions worse), U (word replacement +.34, tell +.97, both rejected), CIDEr (+.154, judge 33/29; and it threw out D), references ("nobody says it" was there in 58 of 76). A better AUROC of a gate three times brought no better decision (SigLIP, the score without class thresholds, the larger detector; RETROSPECTIVE.md, C1). Our own unfair comparisons, withdrawn: Look 69 % against 54 %, 87/13, "tied" 10/5/177. Dozens of ideas were tried on the same 5,000 pictures; the report should say so next to the gain.

## What could be wrong
- F's stored verdicts were read after the rule was fixed, but only pairs that another system also happened to write have one; 24 pairs, 22 pictures.
- cocodev has been read many times. I saw the label counts of E's band on cocodev before I looked at cocofit; the threshold comes from the formula, not from them.
- E uses COCO labels, the eye's own teacher; "dining table" and "bench" labels are generous.
- E is weaker on captioners it was not made for: for ViT-GPT2, BLIP-large and BLIP-2 the band .5-.636 is wrong in 32 of 74 (43 %; break-even 36 %).
- C was put aside once for lack of model time and then run in the same hour; no result was seen in between.
- The November part of the list was read from the notes, not recomputed. Verified in the files today: every number in the tables and in the re-tests, and the judge counts of the first paragraph of the list except LCR2, S-bel, the numbers and the colour step (taken from the protocol and the notes).
