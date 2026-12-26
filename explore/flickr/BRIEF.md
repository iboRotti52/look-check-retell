# Back to the core: Flickr8k captioning with Look, Check, Retell (brief for four agents, 25 Dec 2026)
**What the user wants (their words, translated):** the project should fit its first plain logic and its essence, image captioning on Flickr8k. Plain logic: the captioner writes; **Look** finds the place a word came from; **Check** looks whether the word is true there; **Retell** tells the caption again with that evidence.

**Where we are.** Read `docs/SONUC_DIZINI.md` first (every number and its file), then the end of `docs/RETELL_S4_PROTOKOL.md`. The proposal in LaTeX: `~/Downloads/look_check_retell_proposal_5.tex`.
- Captioner: BLIP, decoder fine-tuned on half A of Flickr8k (3,000 images). System: `explore/learned/{eye_system,verb_system,lcr_rows,spelling,tagger}.py`. Final scorer: `exam.py`.
- It works: CHAIR_i 4.15 -> 1.68 on COCO dev, blind AI judges 200/25 (COCO dev) and 139/22 (Flickr8k validation).
- It drifted from the core in three ways: (1) Check learned from 78,783 COCO images, not from Flickr8k; (2) the main repair is written by the frozen captioner, not by the *trained* evidence pathway of the proposal (CEM+: CHAIR_i 3.51 alone; inside the repair loop it tied with the frozen writer); (3) Look's place shows no reliable contribution; the main table is on COCO.

**How to think.** First count what is lost and where, then ask why, then repair the cause in the simplest way. An idea that only moves a proxy is worth nothing: U and CHAIR misled us several times, the blind judge decides.

**House rules**
- Flickr8k **test** and COCO test (`coco0`-`coco4`) stay unopened. Flickr8k validation, half B, cocofit and cocodev may be read; say which you used for choosing and which for checking. Do not tune on validation.
- Write what you expect and when you would drop the idea BEFORE you see a result, in `NOT.md` of your folder. Report failures as plainly as successes. AI judge = AI judge, a proxy = a proxy.
- Work only in your folder `explore/flickr/<name>/`; change no shared file, propose changes in NOT.md. No commits. Temporary files in a subfolder of your own.
- The Mac has 16 GB: only the agent named "look" may run one model at a time here; the others use stored files on the CPU (`LCR_DEVICE=cpu .venv/bin/python`). GPU work: hand over a script that runs unattended in under 30 minutes on an L4 (paths as in `colab/run_flickr_eye.sh`), tested as far as possible without a GPU.
- Cheap blind judging by another model family: `explore/learned/astra_judge.sh TAG [sheets per call] [instructions]` after `judge_distinct.py make TAG texts.json arm1 arm2 ...`; at most 200 images per agent, use a TAG that starts with `flickr_<name>`; for Flickr8k set `named.fetch = lambda ids: None` as in `explore/learned/final_judge_flickr.py`. Never open key.json before the labels exist.
- Files of the Flickr8k validation run of the present system: `output/reh_exam/explore/combined/out/{sys,verb}_validation*.json`, drafts `output/reh_exam/data/cache/pipeline/A_validation*_lcr4.json`.
- About 40 minutes. Finish with NOT.md: answer first, then numbers with files, then what I should run or change, then what could be wrong.
