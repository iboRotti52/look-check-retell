# Counting errors in image captions (AI reader)
Each sheet shows 4 images, numbered #n, each with one or two captions labelled A, B. Look at the image first, then check every caption by itself. Mark a fault only if the picture clearly contradicts the caption or the thing is clearly not there; what the picture cannot settle is no fault. A missing detail is no fault.
- `object`: names a thing, animal, person or place that is not there, or calls it by a clearly wrong name.
- `action`: a clearly wrong action or posture.
- `count`: a clearly wrong number (also "a dog" for a picture whose subject is two dogs together, or "two" for three).
- `attribute`: a clearly wrong colour, material, size, sex or age, or a wrong relation such as "on" for "next to".
- `broken`: not a word, or a sentence that is ungrammatical or senseless.
Each is 0 or 1.
