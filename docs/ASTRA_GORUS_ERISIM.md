# Astra 6.3: kaybımız fark edilmeyen hatalarda mı? (2026-12-25 20:55, xhigh; kullanıcı: "astraya da sor")

## Soru
You know this project (Look-Check-Retell: find and repair false words in image captions; repository in the current folder, read-only). Your last advice led to the trained eye; since then the system changed a lot. This is ONE question before the method is frozen tomorrow morning. Please try to refute me.

Where to read: docs/SONUC_DIZINI.md (all numbers), the end of docs/RETELL_S4_PROTOKOL.md (today's registrations and results), explore/learned/{lcr_rows,home_eye,one_repair,verb_system,person_word,rider_word}.py. Do not run anything, do not open test outputs (none exist), do not open output/judge/*/key.json.

THE SYSTEM NOW. Draft (BLIP-base, fine-tuned on 3,000 Flickr8k pictures) -> Check asks: is every word real; is every COCO object there (SigLIP2 eye trained on 78,783 COCO pictures; on Flickr8k a second eye taught by 5,500 Flickr8k pictures and their captions, an object is doubted if the mean log-odds of both is below 0); is the action right (share of people who write this verb among those who write it or an excluding verb); man/woman/boy/girl right -> Retell: for a doubted object 50 own captions plus one rewritten at Look's place, among those in which Check believes everything take the one that fits the picture best; for an action or person write the believed word.

WHAT I MEASURED (development, blind AI judges)
- When Check doubts an object or a non-word, the repair is good: 237 better / 17 worse than the draft over four rounds. A false doubt costs little: where the second eye doubted and both together believed, the repaired caption was 14 better / 14 worse.
- But the faults are mostly not doubted. Of 330 of our final Flickr8k captions 92 still have a fault: action 31, object 30 (nearly all outside COCO's 80: bone, shovel, ice cream, playpen), attribute 20, number 18, broken 3. All-caption fault rate on Flickr8k 33.1% -> 30.2% (before the second eye), COCO about -5.8 points.
- Tried for reach and dropped today: word/action eye continued on Flickr8k (knows better what people write: action log-loss .105 -> .093 on held-out pictures, CIDEr up; judged captions 34 better / 43 worse than now); the 96 Flickr8k things with a lower bar (outside COCO AUROC .71, precision .28 at recall .19); LVIS eye (AUROC .86 but reaches 1% of captions; its 21 repairs 10/11); number words ("two" -> "three/several" 36/10, but absent objects 8 -> 9, my written condition failed); an off-the-shelf image-text score on the whole caption (no gain); colours by place (Look and detector near chance on real errors, a matcher .84 on artificial swaps, .52 on real ones).

MY DIAGNOSIS. The loss is no longer in the repair but in the errors that Check does not notice. Knowing what people write is not the same as knowing that a written word is false: caption-taught eyes give the first; only labels of absence (COCO boxes) gave the second. Outside the 80 objects we have no such labels, so reach stops there, and the honest conclusion of the report is "repair is solved better than detection; detection is limited by labels of absence".

QUESTIONS
1. Is this diagnosis right, or is there a simpler explanation in our own numbers (for instance threshold, vocabulary, base rate, the judge's fault count itself)? Name the number that would prove me wrong and where to find it.
2. A false doubt costs almost nothing and a true one gains much. Does that not mean that we should doubt far more, with an open-vocabulary signal of precision about one third (for instance the share of the 50 own captions, or of another captioner's captions, that say the word at all)? Or is the 14/14 misleading, and why?
3. Is there exactly ONE experiment worth running tonight (one L4, about 8 hours, no new human labels, the pictures and models we have) that could move the all-caption fault rate, with your expected effect, the condition written in advance under which it is dropped, and the risk for tomorrow's freeze? If the honest answer is "freeze now", say so plainly.
4. How would you phrase this conclusion in two sentences of the report, without overclaiming?
Answer in at most 600 words, most important first.

## Cevap
**Freeze now. Your diagnosis is right about limited reach, but your explanation for it is too strong.** Your own experiments contain a counterexample.

### 1. What actually limits the system?

The most revealing number is **91%**. In the one-eye Flickr8k rehearsal, approximately 91% of the remaining faulty captions were unchanged by the system. This follows from the 30.24% weighted residual fault rate, 8.4% editing rate and 31% residual fault rate among edited captions ([results](results/lcr_exam_judge_rehearsal.json#L358)). Even perfect repair of every edited caption would gain only another 2.6 percentage points.

But unchanged does not necessarily mean undetected. The missing statistic is **the fraction of residual faults that Check explicitly flagged but Retell failed to remove**. Join the fault judgments with `one_repair.doubts()`, the verb records and the second-eye decisions. A majority there would overturn your diagnosis.

Your strongest counterexample to the absence-label explanation is [the Flickr-only eye](docs/RETELL_S4_PROTOKOL.md#L1888). Without COCO supervision, it recovered 102/108 COCO-eye doubts, produced 123 better versus 16 worse captions, and reduced absent objects from 115 to 15. Its additional doubts yielded 36/13. Caption supervision clearly can teach useful detection.

Vocabulary, frequency and domain are confounded with supervision. Moreover, your COCO training labels are the union of boxes and caption mentions, with absence inferred by omission ([tagger.py](explore/learned/tagger.py#L86)).

### 2. Should you doubt considerably more?

**In principle, yes. The 14/14 does not establish that false alarms are cheap.**

Those were disagreements between eyes, including genuine errors. Among the 47 excluded edits, 14 worsened the caption. Subtracting the registered totals gives absent objects **11 → 10**. Almost no net object gain, substantial turnover. These are preference judgments, whereas your target is whether a caption contains any fault.

The actual one-eye fault counts give a useful calculation:

- Faulty captions repaired: 32/55 = 58%.
- Clean captions spoiled: 3/29 = 10%.
- Break-even precision under those rates: approximately 15%.

One-third precision would therefore be attractive **if those conditional rates transferred**. They probably deteriorate on marginal cases. An unfamiliar noun also escapes the candidate verifier in `one_repair.Belief.ok()`. The replacement can repeat the original mistake or introduce another unchecked noun.

Your latest [own-share result](docs/RETELL_S4_PROTOKOL.md#L2041) is particularly discouraging. Outside COCO, AUROC was .528 and precision approximately .06, albeit with only 14 errors.

### 3. Tonight

**No method-changing experiment.** Even generously applying the 96-word eye’s .19 recall to all 30 residual object faults gives roughly six reachable errors per 330 captions, before repair failures and collateral damage. The four examples you named are themselves outside that vocabulary.

I would spend tonight documenting the residual-fault breakdown above. Another captioner remains scientifically interesting, but its marginal repair utility is unknown, and another selection round on repeatedly inspected development images risks more optimism than improvement.

### 4. Report wording

> On development data, blind AI judges frequently preferred repairs of flagged captions, while most remaining faults occurred in captions the system left unchanged. These findings suggest that broader and more reliable error detection is a major opportunity for improvement, although our experiments do not isolate the contributions of annotation coverage, vocabulary, class frequency and domain shift.