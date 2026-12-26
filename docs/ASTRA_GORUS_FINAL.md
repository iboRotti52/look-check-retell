**Freeze the repair method. Fix the evaluation before freezing it.** I reproduced the development scores from the cached captions, including the clean rehearsal. I found no test-label-dependent caption selection. Both test sets remained unopened.

File references below are relative to `explore/learned/` unless otherwise specified.

## 1. Which claims survive?

**(a) Strong empirical result, overstated causal explanation.** On 1,680 comparable object claims, the eye achieves AUROC 0.990 versus 0.955 for the previous gate (`seeing.json:4–36`). But the backbone, supervision, training volume and coverage changed together.

The action claim is particularly vulnerable. I recomputed the comparison on the **same 123 judged claims** covered by both outputs of the rival model.

| Signal | AUROC |
|---|---:|
| Ordinary verb usage | 0.871 |
| Explicit rival question | 0.853 |
| Difference | −0.018 [−0.106, 0.051] |

The published comparison uses different denominators (`../roots/eylem_sayi/read_words.py:56–60`). Rival-based repair works. Its superior discrimination remains unproven.

**(b) Reverification helps. Necessity and verifier identity remain unproven.** I replayed the final cached candidates, retaining spelling, actions and candidate order, removing subsequent belief filtering while still requiring removal of the doubted class. U fell from 5.25 to 4.70, paired difference **+0.55 [0.10, 1.10]**. Only 14 captions differed. This is useful evidence for rechecking.

**(c) Keep the metric-disagreement finding.** Among the 28 beam examples where telling the name improved U, the judge preferred it eight times and disliked it fourteen times. However, CHAIR actually worsened from 1.54 to 1.58 for that variant (`tell_rows_fit.json:2–46`). The alternative highest-belief variant improved both automatic metrics and lost the judge comparison. An AI judge remains an automatic proxy. Your registered primary endpoint is U (`docs/RETELL_S4_PROTOKOL.md:1636`).

**(d) Replace “adds nothing” with “no consistent incremental benefit established.”** The four-source comparison against elsewhere is actually positive, +0.338 [0.050, 0.625] (`sys_rows.json:1302–1306`), albeit exploratory. Look versus detector remains inconclusive (`look_words_result.json:72–90`, `look_fit.json:72–80`). Neither establishes equivalence.

**(e) Defensible with qualification.** Reversing evidence reduces retention by 70.6 points (`results/retell_interventions_B_cal.json:127–139`). The closer comparison puts CEM+ inside the same repair loop. Frozen rewriting wins U by 0.35 [0.05, 0.70], but judge scores are inconclusive (`seeing_edits.json:209–226`, `judge_seeing_dev.json:72–80`).

**Fairness.** B0 and B0+ are legitimate system baselines. They cannot isolate architectural superiority. Both trained pathways received 2,365 additional Flickr images. Check received 78,783 COCO images with the evaluator’s own definition of presence (`tagger.py:86–92`) plus COCO calibration (`seeing_edits.py:20–29`). Disclose this explicitly. Call the final writer frozen, the system supervised.

## 2. Errors and misleading comparisons

- **The 87/13 headline belongs to the previous system.** All 122 judged outputs match today's `@onepool`, only 55 match today's `@no_action`. Selection also required disagreement with the old system (`sys_rows.py:34`, `judge_distinct.py:26`). Actions' 52/14 combines BLIP and GIT. BLIP alone is 26/11 (`verb_judge_dev.json:2–24`).
- **Confounded ablations.** Only `system` receives actions (`lcr_rows.py:16–17`), yet every paired comparison uses it (`exam.py:88–91`). With actions matched, I obtain:

| Control | U | Final minus control, 95% CI |
|---|---:|---:|
| Elsewhere | 5.30 | −0.05 [−0.35, 0.25] |
| No Look | 5.20 | +0.05 [−0.20, 0.30] |
| Pool only | 5.15 | +0.10 [−0.20, 0.45] |

- **Verification has exceptions.** Orange is excluded (`eye_system.py:27,98`). Failed verification can still accept an edit (`seeing_edits.py:104–106`). This actually happens on dev n1 image 0728, introducing dogs with belief 0.033. Actions exclude every doubted image, including unsuccessful repairs, and exempt existing verbs (`verb_system.py:62,76–77`).
- **Random control is deliberately adverse.** It samples exclusively believed words and forces disbelief (`eye_system.py:32–37,103`). It produces 57 object changes versus 86. Label it a negative control.
- **Gain-rule statistics.** Doubts count as edits (`eye_law.py:29–35`). Prediction uses evaluation prevalence, while label-free prediction does not. Difference intervals resample observed U while holding evaluation-side prediction inputs fixed, losing covariance (`eye_law.py:41–53`). Bootstrap complete images jointly. The registered source-specific constant baseline is missing (`eye_law.py:55`, protocol line 1385). Its dev MAE is **0.75**, beating both 0.80 and 0.87.

## 3. One final experiment

**Blindly judge the actual final system against matched pool-only reranking and B0.** This is your strongest cheap challenger. Use all 185 differing BLIP dev images, randomized presentation, identical captions displayed once, and paired image bootstrap. Override `judge_distinct.py:26` so agreement between repairs cannot exclude draft comparisons.

Only 36 images distinguish the two repairs. Drop any superiority claim over reranking unless the paired judge-score interval is entirely positive and absent-object errors do not increase. Then stop and write. No further training.

The workspace was read-only, so I could not update the project journal.