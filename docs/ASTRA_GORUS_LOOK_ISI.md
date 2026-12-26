## My verdict

**Look’s real job is to recover the intended referent of a potentially wrong word.** Check judges whether a claim is supported. Look should tell Retell what visual content to preserve when correcting it.

Consider a caption saying “a dog running through a field” when the animal is a lamb. Asking a detector for “dog” already assumes the disputed name. Look can locate the animal without that assumption. This is its strongest scientific justification.

But you have yet to demonstrate that this information improves repairs.

## Your four hypotheses

**1. Outside the 80 — pursue this first.** The strongest opportunity is a *misnamed visible object* outside Check’s vocabulary. A completely invented object has no referent to recover. An open-vocabulary detector alone can already check presence. Look earns its place if it helps identify what the captioner misnamed.

You even have an example. Census #112 says “wooden sticks” where the reader identified baseball bats. The detector and Look selected disjoint boxes (`data/cache/pipeline/A_cocofit2_lcr4.json:354208,354264`).

**2. Paired Retell — already implemented, with a confound.** `explore/learned/retell_eye.py:110–119` already supplies attention-weighted image features. But pairing changes every claim to probability .95 and KEEP, while leaving Look unchanged (`:157–158`). The model can solve the task through the action or probability alone. Passing your 25-point gate establishes evidence sensitivity, not spatial dependence. Swap only `e["look"]`, holding every other field fixed, when interpreting that run.

**3. Which object — scientifically plausible, low priority.** Your existing proxy is weak, with only 14 decisive images. More importantly, the implementation collapses repeated mentions to the first occurrence (`explore/combined/offlist_extract.py:23–31`). It cannot distinguish two separately mentioned men. Counts generally require a set of objects, and actions often require relations between objects.

**4. Explanation — defensible fallback.** Call it a predicted grounding or attention trace. Avoid claiming causal explanation. The map predicts the first wordpiece and subtracts a baseline computed over the finished caption (`lcr/look_v4.py:59–76`).

## The single experiment I would run

**Blind, paired outside-COCO repair with competing locations.**

I counted **342 eligible beam images** in your existing cocofit caches, without opening test data. My filters were:

- Unchanged by System 2, concrete `thing` claim outside CHAIR, using the existing vocabulary mapping.
- Look top-1 versus detector box IoU below 0.3.
- Detector `s_claim == s_image`, ensuring the legacy size filter did not suppress its best proposal (`lcr/check.py:145–151`). Look has no equivalent minimum here.

Take one eligible claim per image, chosen deterministically. Generate three repairs with identical prefix, decoder, decoding parameters and crop scale:

1. Full image plus Look-centered crop.
2. Full image plus highest-scoring OWLv2 crop for the claimed word.
3. Full image alone.

Use the frozen captioner and existing rewrite machinery (`eye_system.py:73–82`). Allow the original word to survive. Include the unchanged draft in blind judging.

Have the AI reader assess factual correctness, preservation of the intended subject, and collateral damage. Randomize and deduplicate captions. Count ties. **Primary endpoint is Look versus detector repair preference**, an AI-judged proxy. Report improvement over unchanged drafts and full-image rewrites too.

**Power and stopping.** Ninety independent, non-tied comparisons give approximately 81% power to detect a 65:35 preference using a two-sided exact sign test at 5%. At exactly 90, require at least 55 Look wins. Evaluate all eligible images with a fixed analysis. Require positive net improvement over both additional controls. If fewer than 90 decisive comparisons emerge, or Look fails these gates, stop investing in spatial repair for this submission. Report insufficient evidence where appropriate.

## Two corrections to your results

- I recomputed the +0.20. Only **30 captions differ**, with eight U wins, two losses and twenty ties. The entire aggregate gain comes from six additional proxy-supported objects. Unsupported removals are identical (`sys_rows.json:3–18,51–66`). Pool-only ties System 2 despite 40 different captions.
- The celebrated 10/13 versus 3/13 comparison gives Look three weighted regions and the detector one (`explore/roots/look/base.py:51–54`, `meant.py:18–20`). It also samples disagreements. That is promising exploratory evidence, not a clean location comparison.

Keep Look in the system regardless. Let this experiment determine whether you claim a repair contribution or a grounding contribution.

The workspace was read-only, so I could not update the project journal.