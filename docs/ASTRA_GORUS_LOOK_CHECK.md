# My verdict

**I would build the supervised region classifier. I would postpone learning the attention heads.** I found a problem with the localization comparison that materially changes my confidence in Look’s apparent advantage.

## 1. Why Look appears not to help Check

I joined `look_referent.json` with the original pipeline records. Here is what I found among the 68 wrong claims with a possible referent.

| Localization at IoU ≥ 0.5 | Claims |
|---|---:|
| Both succeed | 33 |
| Only Look succeeds | 14 |
| Only detector succeeds | 4 |
| Both fail | 17 |

**Nine of Look’s 14 exclusive successes are boxes the detector baseline was forbidden to select.**

`lcr/check.py:145` applies the old minimum-size filter of two BLIP patches. Look has that filter disabled. In the 49 cases where the detector retained its unrestricted maximum score, Look and the detector each succeeded 32 times.

This does not prove the entire advantage disappears. It does mean the reported 69.1% versus 54.4% is an unfair comparison. Fix this first.

There are three further issues with your diagnosis.

- **The label mismatch is real.** CHAIR rewards image-level existence. A correctly localized sheep cannot establish that there is no dog elsewhere. However, local evidence could still distinguish convincing false detections from genuine ones, so the label alone cannot explain the null result.
- **The naming eye is probably insufficient, but useful already.** The later `named.json` experiment found 76/111 correct alternative names against 58/111 elsewhere. Naming improved utility over its spatial control by +0.43 [0.16, 0.72], yet lost 0.30 against the established repair system. That points toward a second bottleneck — deciding when a replacement is trustworthy.
- **Rival comparison already exists.** `region_evidence.py:400` penalizes the claimed class when an exclusive rival scores higher, with weight 2. Both your global and local S4 margins use this. The new wide classifier lacks that explicit comparison.

Also, 69.1% means 47/68 qualifying errors out of 150 total. A baseball glove counts as a possible referent for a hallucinated ball. These are human boxes, but the intended referent is an automatic proxy.

## 2. What I would build in 30 hours

### Hours 0–10 — A supervised naming model

Use `region_probe.py` as the starting point.

- Frozen OWLv2 proposal embeddings, objectness and box geometry.
- COCO train2014 exclusively. Positive proposals at IoU ≥ 0.5, negatives below 0.3, ignore ambiguous overlaps and crowd regions.
- Train an 81-way linear classifier with cross-entropy. Include difficult negatives with high detector confidence. Calibrate probabilities on separate training images.

Compare against class-centered zero-shot queries on **identical proposals**. This isolates the contribution of supervision.

### Hours 10–20 — Separate detection from diagnosis

Keep LCR-stack as the baseline. Train two decisions.

**Presence.** Estimate whether the noun exists anywhere using the current signals plus the supervised image maximum. Use weighted binary cross-entropy against CHAIR labels.

**Replacement.** Estimate which alternative describes the attended object. Retain Look’s three proposals and aggregate their class distributions using normalized attention weights. Include the claimed-versus-best-rival margin, background probability, disagreement between proposals and captioner support for the alternative.

Train this second decision using correctly grounded training nouns and synthetic substitutions between plausible rivals. Include absent-object and ambiguous examples where abstention is correct. Measure transfer on natural errors.

Pass the alternative name and confidence explicitly to Retell. Make the minimal grammatical substitution when confident, otherwise retain the existing cascade. Your proposed 0.5 threshold is a reasonable pilot, but sampled background frequencies make raw softmax confidence unreliable.

### Hours 20–30 — Improve Look only if justified

Learn 144 nonnegative, softmax-normalized head weights over the existing signed attention maps. Optimize the negative log probability mass assigned to proposals matching the human box. Regularize toward the current head mixture.

Start with training images containing one instance of the mentioned category. Test generalization to wrong nouns and multiple-instance scenes separately.

I would prioritize the naming experiment over generating all 82,783 images’ sampled captions.

## 3. The one-hour experiment

Your 4,000-image probe pilot is sensible. Run a paired factorial comparison on cocofit.

| Location | Zero-shot | Supervised |
|---|---|---|
| Look | ✓ | ✓ |
| Unfiltered detector | ✓ | ✓ |
| Elsewhere | ✓ | ✓ |

Also evaluate the proposal best overlapping the human box as an oracle.

**Drop the classifier if it cannot improve naming even at oracle locations.** Drop learned Look work if supervised naming succeeds but Look cannot outperform the unrestricted detector. Do not require the detector to beat elsewhere as an adoption condition for Look.

## 4. Code and experimental risks

- `universal.py:30` defines coverage by vocabulary membership. `wide_decide.py:56` assumes this equals actual gate coverage. I verified **four of the 30 supposedly off-list dev errors fall through both routes**, including wakeboard and desk. Route by actual eligible claims.
- `u_train.py:24` computes class centers before cross-validation using label-dependent sampling weights. Fit centers inside each training fold.
- `u_train.py:48` mishandles tied AUROC scores. Give ties half credit.
- `universal.py:88,111` silently reuses limited pilot shards under production filenames. Validate image counts and configuration before resuming.
- `region_probe.py:68–82` selects weight decay and reports accuracy on the same holdout. Reserve an independent evaluation fold. Cross-fit probe predictions when training downstream models on overlapping images.
- Repeated dev inspection makes dev exploratory. Preserve the final test as the independent assessment.

## 5. How to measure Look

Blindly annotate natural errors with an intended box, **no visible referent**, or ambiguous. Report localization, correct naming conditional on localization, joint box-and-name accuracy, and actual repair utility with identical gates and rewriting rules.

Include a shuffled-attention control and unrestricted detector control. Bootstrap by image.

My central question would be **whether knowing where BLIP looked improves the choice of replacement once the visual classifier is held fixed.** That is the strongest potential contribution of Look.

All checks were CPU-only, using stored fit/dev records. Test remained closed. The workspace was read-only, so I could not update the project journal.