# My verdict

**Keep LCR-stack as the working system. Spend the remaining time improving Check's coverage and learning when a replacement is worth making. Give Look one decisive experiment.**

I think the owner's intuition is sound for one particular kind of hallucination. The fundamental problem is that you are treating several different mistakes as though they were all misclassification.

Consider three actual dev examples from your saved records.

| Draft | Possible alternative from human boxes | What should happen |
|---|---|---|
| A dog is sleeping under a tree | Cat | Replace the noun |
| A player prepares to hit the ball | Baseball glove | Reconsider the action |
| A hospital room with a bed and a chair | Bed | Remove the unsupported chair |

Even a perfect region classifier cannot solve all three through substitution.

## 1. Look — measure the information it contributes

I joined the current stack decisions with `look_referent.json`. The result changes my assessment of the available opportunity.

| Ordinary beam captions | Fit | Dev |
|---|---:|---:|
| CHAIR-wrong claims caught | 41 | 30 |
| With a boxed alternative in the same supercategory | 22 | 9 |
| Look hits one at IoU ≥ 0.5 | 16 | 6 |
| Current repair omits an available alternative among those hits | 9 | 5 |

These alternatives are automatic referent proxies. Even so, the opportunity is surprisingly small.

On those six dev hits, replacing **every** wrong noun with a new correct noun would improve today's U by at most **+0.25** under the single-object substitution assumption. Two already earn the maximum +2.

**Build:** Finish `region_control.py` and the registered `probe_report.py` experiment. Add three measurements:

- Proposal recall at IoU ≥ 0.5, before selecting a box.
- Joint success requiring the predicted name to match the *particular human box* that the selected proposal overlaps. Currently `kin[j]` accepts any sibling name anywhere in the image.
- The registered perfect-gate chain. The current implementation runs `C.worst(T,p)` only. Use the `np.where(y,1.,p/2)` construction from `named.py`.

Also freeze the zero-shot class centres from fit instead of recomputing them on dev in `eyes()`.

**Cost:** 0 additional GPU hours after the running jobs.

**Kill:** Follow the registered criteria. If the supervised eye fails even at oracle locations, abandon it. If Look cannot beat unrestricted detector localization with a fixed eye, abandon learned attention heads. Retain whichever spatial contribution the controlled experiments actually establish.

## 2. Naming — learn the value of the replacement

I rescored all 95 differing outputs in the earlier `named_diff.json` experiment, across fit, dev and GIT.

| Proposed alternative | Cases | Total utility difference against the previous repair |
|---|---:|---:|
| Supported by COCO | 46 | +31 |
| Unsupported by COCO | 49 | −52 |
| **Total** | **95** | **−21** |

This reproduces the reported −0.30 per 100 images. The promising observation is that among the 31 cases where the proposed name was supported and absent from the previous repair, naming gained **+32**, with zero negative utility differences.

That is an oracle diagnosis, but it identifies exactly what to learn.

**Build:** Run the registered 0.5 chain unchanged first. If naming improves, pre-register one additional experiment.

Create `replacement.py`. On train2014, generate alternative names for actual wrong claims, correct claims and plausible synthetic substitutions. Train a small logistic classifier predicting whether the proposed alternative is supported. Use:

- Local alternative probability, background probability and rival gap.
- Global alternative probability.
- Agreement across Look's three proposals.
- Captioner support for the alternative and the likelihood change of the complete substituted sentence.

Cross-fit the eye or use disjoint training images. Preserve the original suffix with `probe_report.swap()`.

The useful mathematical distinction is that with calibrated image-presence probabilities \(p\) for the original and \(q\) for a new alternative, expected utility is \(1-2p\) for deletion and \(2(q-p)\) for substitution. Substitution beats deletion when \(q>0.5\). Beating the existing cascade is harder, so measure that difference directly.

**Cost:** 1–3 additional GPU hours, reusing training drafts. Calibration is CPU work.

**Kill:** No positive actual fit utility difference against stack, failure against the spatial control, or worse blind caption judgments. Do not reopen with another threshold.

## 3. Coverage — the highest-priority investment

The dev denominators explain why the earlier extension struggled.

| Group | Wrong | Total | Error rate |
|---|---:|---:|---:|
| Currently checked | 59 | 1,094 | 5.39% |
| Other COCO objects | 30 | 698 | 4.30% |
| People | 14 | 916 | 1.53% |

I ran an exploratory CPU person gate using `logit(rec_det.s_image)` and the 50-draw person share, with `final_gate.fit()`.

- Fit, out of fold: AUROC 0.983, five wrong and four correct flagged.
- Dev: AUROC 0.994, four wrong and zero correct flagged.

Yet two of those four dev successes were **“mother” describing a zebra and “pitcher” containing roses**. CHAIR interprets both as people. This is why 44 should not be described as 44 verified real errors.

**Build:** Complete `universal.py → u_train.py → wide_decide.py → wide_edits.py`. Keep the registered weighting and adoption criteria. Audit person and off-list outcomes separately. Add a coverage accounting assertion and conservative handling of ambiguous person words.

Three implementation issues remain:

- `wide_decide.py:56` accidentally comments out both `y` and `X` assignments. `outside()` will fail.
- `eye_signals.py` drops missing shares. I counted 38 missing off-list fit claims, including three errors. Report these explicitly.
- `wide_edits.score()` evaluates the outside route separately. Also measure incremental U against **the complete stack**, resolving collisions through one claim per image. Its current acceptance expression differs from the written dev+GIT criterion.

**Cost:** Budget 6–12 L4 hours or roughly 3–7 A100 hours for wide training and extraction, plus 1–2 hours for edits. These are estimates. Project completion from the first full shards.

**Kill:** The written utility and blind-review criteria. High AUROC alone earns no expansion.

## 4. Recall — recover disagreements selectively

The blind audit suggests annotation noise, but genuine misses remain.

Among the **17 additional dev claims** stack would flag by moving from 0.5 to 0.648, six are COCO-wrong. The blind AI audit calls four absent and two uncertain. Eleven additional claims are COCO-supported.

The global threshold change remains unattractive.

**Build:** Evaluate the registered `stack2` and the supervised eye's image maximum and local rival margin. Report newly caught wrong claims, newly doubted correct claims and actual utility on disagreements, alongside AUROC. Keep 0.5 fixed.

**Cost:** Shared with wide Check, under one additional GPU hour for missing rewrites.

**Kill:** The registered stack2 criteria. Leave unresolved misses alone if the added evidence cannot discriminate them.

## 5. GIT — separate calibration failure from repair failure

I decomposed the forecast using `law_parameters.json`.

| Calculation | U |
|---|---:|
| Label-free prediction, expecting 55.7 wrong among 72 doubts | 3.16 |
| Same formula with the actual 45 wrong | 2.04 |
| Actual repairs | 1.65 |

**About 74% of the forecast error comes from estimating which doubts are justified.** The remainder comes from different repair outcomes.

GIT's valid vocabulary and phrasing can be unlikely under BLIP. Both the learned hidden states and sample shares inherit BLIP's preferences. This is consistent with known [calibration problems under distribution shift](https://proceedings.neurips.cc/paper_files/paper/2019/file/8558cb408c1d76621371888657d2eb1d-Paper.pdf).

**Build:** Preserve the registered `newcap.py` forecasts untouched. Separately generate GIT drafts on cocofit and fit an intercept and slope on the frozen stack logit. Compare calibration, precision and actual edits against frozen stack and clean. Explicitly label this supervised adaptation.

**Cost:** Approximately 0.5–1.5 GPU hours.

**Kill:** No improvement in fit out-of-fold log loss and realized utility. Drop the universal label-free forecasting claim if the registered external reading fails.

## 6. Visible effect — accept the base rate

I counted **102 distinct dev images** containing the 103 non-orange CHAIR-wrong objects. Even perfect identification would target only 5.1% of ordinary captions.

The current system changes 1.9%, while CHAIR_i falls from 4.15% to 3.18%, a 23.4% relative reduction. That is substantial if independently confirmed.

Show ordinary captions and the existing harder n1/n2 drafts separately. Stack already achieves U 1.40, 2.85 and 5.35 respectively. For the demonstration, show the selected box, competing names, decision and final sentence, including an abstention and a failure.

**Cost:** Zero GPU hours. **Kill:** Any attempt to increase edit frequency that sacrifices utility or caption quality.

## 7. The integrated design and five-page story

I would call the architecture **selective grounded repair**.

```text
Look   → Where is the intended object? Three proposals.
Check  → Is the original supported anywhere?
         Is there a credible alternative at this location?
Retell → Keep / substitute / existing repair cascade.
```

Each stage has its own measurement. The central research question is whether spatial evidence improves selective correction, with a valid negative answer if it does not.

Use one page for motivation and related work, one for method, one for evaluation, one for results and ablations, and one for limitations, examples and references.

Keep H2 as the primary endpoint. Report H1–H6 compactly. Disclose repeated dev inspection, reopened decisions, AI judging, and CHAIR's limitations. Use paired image bootstrap intervals. Freeze every adopted script, weight, gate and decision rule through `final.py` before the single independent evaluation.

## The next 36 hours

| Hours | Work |
|---|---|
| 0–2 | Finish probe, fix evaluation bugs, record remaining decisions. |
| 2–14 | Wide Check on the available GPU. Run probe analyses and prepare report tables concurrently on CPU. |
| 14–17 | Wide decisions, missing edits, blind review. |
| 17–20 | Conditional replacement experiment if the eye passes. |
| 20–22 | GIT calibration if time remains. |
| 22–26 | Integrate accepted components and matched controls. |
| 26–31 | Full dev rehearsal, reproducibility checks and demo. |
| 31–34 | Report, decision ledger and freeze preparation. |
| 34–36 | Failure buffer. No new experiments. |

**Drop in order:** GIT adaptation, learned replacement, larger region training. Drop attention-head training and further captioner variants now. Protect the rehearsal and independent evaluation.

My recommendation is to make **wide Check the main investment, grounded replacement the scientific experiment, and today's stack the guaranteed fallback**. A successful project does not require every proposed mechanism to win.

All new calculations were CPU-only on stored fit/dev records. No neural models ran, the held-out test remained closed, and the read-only workspace prevented journal updates.