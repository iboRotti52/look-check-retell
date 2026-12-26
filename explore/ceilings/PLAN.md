# Route 4: blind judging of Retell outputs (written 2026-12-23, before any LCR-S or COCO output was seen by the judge)

**Disclosures.** The AI judge (Claude, route 4) recommended "subtract only" and is therefore not neutral. It has already seen B0,
LCR-G and a rule edit on the 49 B_cal images S4 contradicts, so nothing on B_cal counts as confirmation. Decisive evidence:
fresh COCO dev images, with humans labelling part of the same items. AI labels are always called "AI judge", never "human".

## Question
Against the draft (B0) and against its own random twin (`@rand`), does a system remove wrong objects without losing
correct ones, breaking sentences or making them say something false?

## Sampling
- Unit: image. A system can only matter where its caption differs from the draft, and the exact share of changed captions is known.
- One seeded permutation of the images. For each system, the first `m` images in it whose caption differs from the reference form
  that system's sample (a simple random sample of its changed images). Systems share images where possible.
- An image shows every distinct caption of the compared systems once; identical captions are merged.
- AI: m = 120 per system. Human: one comparison (dev winner against draft), 70 images, each labelled by two of five people;
  every pair of people shares 7 images, each person has 28 (planned at 30 s each, about 14 minutes; not yet timed).
- Precision (planning assumption SD <= 0.8 for a per-image -1/0/+1 score): 95% half-width about +-0.14 for m = 120, +-0.19 for 70.
  Effects smaller than that will be called undecided.

## What is judged, per caption
1. **Wrong words**: nouns naming an object or person that is not there, or is something else. Wrong colour, number, gender or age is not
   an object error. A defensible name is right (couch/sofa, "toy" for a ball). When in doubt do not mark; tick "unsure".
2. **Broken**: not an acceptable English caption (missing noun, dangling preposition). Style and missing punctuation do not count.
3. **False statement**: objects may be right but the sentence claims something untrue ("a man sitting on a cellphone").
4. **Best**: which caption(s) describe the image best overall. Several can be ticked: that is a tie.
**Correct objects lost** is computed, not asked: nouns of the draft that were not marked wrong and are missing from the output
(lemmas, vocabulary synonyms merged).

## Blinding
Captions are shuffled per item and shown lower-cased without punctuation, because the edit operator strips it. The key sits in a
separate file; the judge does not open it, `coco_eval_*`, logs or CHAIR results until labels are saved. Labels are not edited afterwards.
Limit: a broken sentence can betray an editing system. Preference is therefore reported next to the other three, not alone.

## Analysis (fixed)
- Per system, on its own sample, output minus draft: wrong objects, correct objects lost, broken, false statement, better/worse/tie
  (better: ticked best and draft not). Image bootstrap, 2,000 draws, 95%. Also scaled by the changed share to "per 100 images".
- Unsure items: kept; the table is repeated without them.
- System against `@rand`: difference of the two means, bootstrapped independently (the images differ).
- **Reading rule.** "Works": wrong-object interval below 0, better minus worse not below 0, and broken + false statements rise by less
  than wrong objects fall. "Harmful": better minus worse interval below 0. Anything else: "undecided".
- Several systems are compared without multiplicity correction; stated in the report.
- **Agreement.** Human-human: Cohen's kappa over the double-labelled items for "has a wrong object" (caption), "broken", "false",
  and three-way preference (item). Lower-numbered person is always rater 1; raw agreement is printed because kappa collapses for rare labels.
  AI-human: same kappas, AI against each human label, on the same items labelled by the AI before it sees human answers.
- Human estimate: mean of the two people per image. No adjudication; disagreement is reported.

## What would make us drop it
Human kappa for "wrong object" below 0.4: report humans descriptively only. AI-human kappa below 0.4: AI judgements leave the report.
