# Expectations, written before any run (agent "denetim", 25 Dec 2026)
- I expect at least one failure that stops the test on the VM: exam.py freezes JUDGE.md / FAULTS.md, pack_final.sh packs only .py/.sh/.json.
- I expect no code for: the Flickr8k test judge (final_judge_flickr.py is tied to validation), the fault count on 200 random Flickr8k test images, a printed verdict for LCR minus @words.
- I expect old judge folders (final_beam, final_git) to be reused silently if the test uses the same names.
- A finding counts only if a command in a temporary copy, on development data standing in for the test, shows it. Otherwise it is listed as "read, not run".
- Stop: all steps from freeze to the read judge have run once in the copy with my patches, or 60 minutes. No test image, caption or score is opened; the test manifest in the copy is replaced by the dev one before anything reads it.
