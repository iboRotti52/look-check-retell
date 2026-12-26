# Temelden arama: ortak bilgi (24 Aralık gecesi)
Project: Look-Check-Retell (LCR). A frozen captioner (BLIP, decoder fine-tuned on half of Flickr8k) writes a draft; Look finds where it looked while writing a word; Check asks "is this object in the image?"; Retell repairs the caption; Check looks again.

What happened today, because it shows the way of thinking we want:
- Check was a mix of indirect signals (AUROC .955). Someone asked: which question should Check answer, and did we ever teach it that question? We trained an "eye" (explore/learned/tagger.py) directly on "is object o in the image" with COCO train2014 human labels. AUROC .990, net utility U on dev 1.40 -> 3.70, CHAIR_i 3.18 -> 1.70, blind judge 126:21.
- Then a census of ALL faults in 120 random final captions (output/judge/census/labels.json, explore/learned/census.json): 40% have a fault; wrong action 18, wrong count 11, wrong object 10 (mostly outside the 80 COCO names), broken words 10. The captioner breaks off rare words ("giraf"); forcing real words (explore/learned/spelling.py) gave U 3.97 -> 5.80 and CIDEr 1.029 -> 1.047 on cocofit.
Lesson: count what is really lost, find the CAUSE, then fix the cause with the simplest thing. Do not add signals on top of signals.

Where things are: docs/RETELL_S4_PROTOKOL.md (from "Bakan göz" on), docs/BEKLEYEN_ISLER.md (what is already running or planned: do not redo it), AGENTS.md (rules), explore/redteam/REVIEW5.md (latest review).
Data: cocofit0-2 = 3,000 COCO val2014 images for fitting and exploring (use these); cocodev0-1 = 2,000 for one-time exams (do NOT score ideas there); coco0-4 and the Flickr8k test split are closed: never read them.
  drafts  data/cache/pipeline/A_<split>{,-n1,-n2}_lcr4.json (id, draft, claims with Look's regions); eye  data/cache/learned/tag_<split>.npz (logits of 80 objects), belief in explore/learned/seeing_belief.json; system output  explore/combined/out/eye_<split>{,-n1,-n2}.json (doubted word, edits, final text); 50 captions of doubted images  explore/combined/out/seeing_edits_fit.json ["pool"]; human captions and boxes  data/coco/karpathy_fit.json, data/coco/instances_val2014.json; boxes of proposals  data/cache/learned/probe_own_cocofit*.npz.
  Code to load it all: explore/learned/eye_law.py load("fit", "beam", metric); see explore/learned/census.py and spelling.py for short examples (sys.path set-up included). Python: .venv/bin/python with LCR_DEVICE=cpu.
  Pictures: explore/combined/named.py fetch(ids) downloads COCO val images; output/judge/... shows how to make sheets; look at pictures with the Read tool.

Rules
- Measure on stored data first. The Mac is short of memory: no model over about 1 GB, one model process at a time in the whole project (check `pgrep -fl "explore/|scripts/"` first; if one runs, wait or work without a model). Every command under about a minute. No browser, no Colab: if an idea needs a GPU, write a ready script (resumable, tested on 2-3 images or on made-up data) and say what it costs.
- Do not edit existing files. Put your code and notes in your own folder explore/roots/<your name>/. Scratch files under /private/tmp/claude-501/s/657790406388/scratchpad/<your name>/.
- Write down what you expect BEFORE you compute it, and the result that would make you give the idea up. A negative result with a reason is a good result. Every number comes from a script you keep. Automatic proxies are called proxies; your own look at pictures is an AI reading, not human annotation.
- No new human labelling by the team. No commits. Turkish, plain and short in NOT.md (at most about 90 lines): what is lost and how much [measured], why, the simplest fix, what you measured, what it would cost, what could be wrong.
- Final message: at most 25 lines: the one finding that matters most with its numbers, the fix you recommend with expected gain and cost, and what you ruled out.
