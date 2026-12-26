# Saturday, walked through (agent "denetim", 25 Dec 2026)
**Answer: as the files stand, the test would not start.** The freeze lists JUDGE.md and FAULTS.md, the package leaves them out, and the machine refuses. Nothing found would have changed a caption or a score silently, but five more things would have cost results, time or a wrong sentence. All are repaired in `saturday.patch`; with it the chain freeze -> package -> coco, law, flickr -> archives -> sheets -> judge -> reading ran through once.

How: copies of the project outside it. cocodev + cocofit stood in for the 5,000 test images, Flickr8k validation for its test; the real test files were not copied or opened. No freeze file was made in the project. **Not run:** the GPU steps (their stored outputs were used), Colab, Astra (a stand-in answered with made-up scores).

## Findings, by damage
| # | What happens on Saturday | Shown by | Repair |
|---|---|---|---|
| 1 | Every test target stops: "changed since the freeze: FAULTS.md, JUDGE.md". The rehearsal cannot show it, it skips this check | freeze + pack_final.sh + exam.py coco | the package takes the freeze list itself and is compared with the freeze on the Mac; refuses if they differ |
| 2 | **If "say" goes in:** the control @pool keeps the old choice, so LCR - @pool holds the choice rule and looks like a win for Look: U +0.50 [0.05; 1.00] on cocodev. With the same choice +0.05 [0.00; 0.15]; captions that differ 53 -> 15. The judge's "LCR against re-ranking" has the same fault | tmp/poolcheck.py | after_choice.py (pool gets the choice; the recipe in the freeze names it) |
| 3 | **If "say" goes in:** the archives lack rival/tag_*.npz, so no sheet can be made and nothing rescored on the Mac; the machine may be closed by then | FileNotFoundError tag_coco0.npz | run_exam.sh packs them |
| 4 | The primary test is never named. The scorer prints 14 rows alike, the freeze file says only "LCR". The number is right, it stands in row LCR@words as LCR_U_minus_this | exam.py | prints and stores PRIMARY and SECONDARY with "holds"; the freeze stores the test in words |
| 5 | One malformed Astra answer blocks a round for good: it is kept, and the same command never asks again (0 calls) | stand-in judge | set aside as .bad, only that call is repeated |
| 6 | Judge: names `beam`, `git` are taken by development. Old labels.json stays beside the new sheets, and final_read_beam_git.json (the 200/25) would be overwritten | final_judge.py ... beam:200 | own names (final_test_...); folders with older sheets, labels or answers are refused |
| 7 | No code for the fault count on 200 random Flickr8k test images; final_judge_flickr.py is tied to validation (final_judge.py does accept `test`) | read, then run | exam_judge.py: unpack, make, read |
| 8 | parts/exam.part-* are not renewed by pack_final.sh; those there now are from the 03:44 package (no once.py, no freeze) | sizes | pack_final.sh splits it |
| 9 | The setup dies at one GitHub error (the API gave 504 today) and waits without a word if a part is missing | curl; stand-in | four tries; says what it waits for |
| 10 | The rehearsal had two COCO parts, the test has five: four processes at once on an A100, never tried | read | JOBS=2 can be given |

**Checked and fine:** all scorers on 5,000 images (about 1.5 minutes); a finished score is not repeated; released decoder_A.pt and class_queries_single.npy equal the frozen ones; all weight parts have the right sums; B0+/CEM+ on Flickr8k validation, never run before, ran on 8 captions; once.py and the resume after a limit work; choice.py and its apply.sh work (cocodev U 5.65, primary 4.10 [2.80; 5.50]).

## Decide before the freeze
1. **Look may come out "significant" and tiny.** The protocol predicts no separation from @no_look. On the 5,000 stand-in images it separates: +0.28 [0.06; 0.52], with "say" +0.10 [0.02; 0.20]. (cocofit is in there and was used for tuning, so this flatters.) Write the reading now.
2. Write a prediction for the new primary (dev 3.70 [2.55; 5.00]; with "say" 4.10). The protocol has one only for the old test.
3. The gain rule (law) describes the system without "say" (row LCR@first). Name it so in the report.

## What to apply, in this order
    bash explore/dalga2/denetim/apply.sh                            # 16 tests; refuses if a file has changed since
    # only if "say" passes:
    bash explore/genel/ilk_ilkeler/integrate/apply.sh && .venv/bin/python explore/dalga2/denetim/after_choice.py
Then one full rehearsal with the new package, not frozen: `run_exam_setup.sh rehearsal law_rehearsal flickr_rehearsal`. The Flickr8k part has new steps that no GPU has run.

## Checklist for Saturday
Times: A100, scaled from the file times of last night's rehearsal; on an L4 expect several times that.

1. **Tests** (minutes). Any failure: do not freeze.
2. **Freeze** (seconds): `LCR_DEVICE=cpu .venv/bin/python explore/learned/exam.py freeze`. From here no file of the list may change. If one must, before any test caption exists: delete results/retell_frozen.json, write why in the protocol, freeze again.
3. **Package** (seconds): `bash colab/pack_final.sh exam_job`. Must say "files checked against the freeze". If it names files: put them back, do not freeze anew to silence it.
4. **New machine**, strongest card. Upload to /content the parts exam 2, b0plus 11, cemplus 11, tagger 3, rival 3. **Start the run before the watch cell**; watch.py starts the old training queue (run_all.sh) if /content/all.log is missing:
   `cat /content/exam.part-* | tar xz -C /content && cd /content/job && (setsid bash colab/run_exam_setup.sh coco law flickr >> /content/all.log 2>&1 &)`
   then the watch cell. Setup about 10 min (a guess), coco 40, law 40, flickr 25: **about 2 hours**, not 1.5.
   - A part FAILED: read the log it names, then `bash colab/run_exam.sh coco` (or law, flickr), then the ones after it. Finished parts are skipped. Out of memory: `JOBS=2` in front.
   - Machine lost before a score was seen: new machine, same commands. No second reading; note it.
   - Machine lost after the captions were downloaded: do not generate again. Score on the Mac: unpack (step 5), then `bash explore/dalga2/denetim/rescore.sh` (a minute, COCO part).
5. **Archives on the Mac** (seconds): `LCR_DEVICE=cpu .venv/bin/python explore/learned/exam_judge.py unpack ~/Downloads/exam_coco.tgz ~/Downloads/exam_law.tgz ~/Downloads/exam_flickr.tgz`. Goes to output/exam_test, scores to results/. It stops if results/ already holds other numbers. Close the machine only when it no longer says "not in the archives yet".
6. **Read** PRIMARY in results/lcr_exam_coco.json, then compare with the predictions.
7. **Sheets** (2 min, downloads up to 400 COCO pictures): `LCR_DEVICE=cpu .venv/bin/python explore/learned/exam_judge.py make`
8. **Judge**, fresh Astra window, the five commands that step 7 prints, one after the other; 42 calls on the stand-in data. "STOPPED": same command after the limit. "missing: [...]": same command now. "N calls ran a command" above 0: look into calls_5/log*.txt whether it opened key.json, and say so in the report.
9. **Read** (seconds): `LCR_DEVICE=cpu .venv/bin/python explore/learned/exam_judge.py read` -> results/lcr_exam_judge.json.

## What could be wrong
- The GPU steps on five COCO parts, memory and times are extrapolated.
- rescore.sh was run for COCO only; the law part needs its own files copied the same way.
- verb_system.py writes its file in one go: a machine killed in that second leaves a broken JSON, which stops loudly. Delete the file and go on.
- The patch was cut at 10:45; apply.sh refuses if another agent has changed these files.
