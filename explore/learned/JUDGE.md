# Blind judging instructions (AI judge; never open key.json, texts.json or any script output)

Each sheet shows 4 images, numbered #n, each with captions labelled A, B, C … (the number differs from image to image). Look at the image first, then judge every caption by itself:
- `absent`: 1 if the caption names an object that is not in the image (a wrong name for a visible object counts as absent), else 0. If you cannot tell, 0.
- `broken`: 1 if the sentence is ungrammatical or makes no sense, else 0.
- `score` (1–5): how well the caption describes this image. 5 = correct and natural; 4 = correct with a small flaw or missing detail; 3 = one clear error or a vague caption; 2 = main content wrong; 1 = unusable.
  Judge meaning, not length. Identical captions must get identical labels.
Write `labels.json` next to the sheets: {"1": {"A": {"absent": 0, "broken": 0, "score": 5}, "B": …}, "2": …}. Every number and every printed letter must be present, and no other letter.
