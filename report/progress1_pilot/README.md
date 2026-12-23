# Partial human pilot — 23 December 2026

Adapted from Zeynep Bahar Deniz's [PR #5](https://github.com/iboRotti52/look-check-retell/pull/5), commit `2c916202691225f702e1705a88a606ca30e62c02`.
The pilot section is integrated into the already revised report at [../progress1/main.tex](../progress1/main.tex), not the older duplicate progress-report source. This preserves the previous review fixes. The pre-pilot compiled PDF is an historical artifact, not the updated source. Do not commit a rebuilt PDF containing dataset overlays to the public repository. The new image-bearing figure and PDF from PR #5 have deliberately not been copied.

- The CSV is Zeynep's original export; 101/304 complete cards, 348 labelled nouns (283 correct, 47 incorrect, 17 uncertain, 1 not-object), 85 boxes. These are descriptive counts of a targeted sample, not a natural error rate.
- The partial JSON is the author's result, not independently recomputed here: the blind key is intentionally withheld. Random stratum: 3/37; removal harm: 37/48; correct substitute among misidentified replacements: 6/7. Do not treat one annotator as gold data.
- Finish all 304 cards and obtain independent labels from a second annotator on the same page; **do not inspect the CSV, key, prior labels or examples first**. Then adjudicate and run script 10. Save remaining CSVs separately. Do not regenerate or overwrite the original page/key or change the seed/strata.
- The existing annotation page used historical `data-v1` records with `--allow-unrewritten-s4`; witness boxes are not verified. P6 only runs after the local S4 record artifact passes script 39; refresh witness boxes with exact claim identity and unchanged action/substitute checks, not by resampling.
- The stand-alone scoring script accepts the held-back key after independent labels have been collected. Aggregate pilot numbers are provisional until then.

The original PR remains the provenance for the full original report and the uploaded figures. The dataset image-bearing report and annotation HTML should stay in the group's private sharing channel.
