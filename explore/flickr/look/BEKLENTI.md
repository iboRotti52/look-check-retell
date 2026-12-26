# Written before any count or measurement (25 Dec 2026)
Data: half B (3,000 images, drafts the captioner never trained on) for choosing; Flickr8k validation (1,000) only to check what B chose. Test unopened.
Claim under test: for an ATTRIBUTE of one particular thing (colour of a garment or a dog) the place is indispensable, and the captioner's attention at the word knows WHICH thing.

**Step 0, count.** Drafts naming a coloured thing; colour wrong (references = weak proxy, then a blind reading of a sample); of the wrong ones, how many are *misbinding*: the said colour is really in the picture, on another thing of that kind. Only those are invisible to an image-level Check by construction.
Expect: about half of the drafts name a colour, 10-15% of those wrong by the proxy, about half of these truly wrong by eye; misbinding under a third of the wrong ones, i.e. about 1% of captions.

**Step 1, does Look know which? (no colour reader needed)** Human captions of B with human boxes, forced through BLIP. Phrase "red shirt" has its own box G; the picture has at least one other human-boxed thing of the same type. Hit = the chosen proposal has IoU >= .5 with G. Choosers: Look at the step that predicts the colour, at the step that predicts the noun; detector asked for the noun; detector asked for "red shirt"; largest; random other.
Expect: Look 50-60%, detector(noun) 40-45%, detector("red shirt") 60%. Look wins the step if Look - detector(noun) >= +10 points with the 95% interval above 0. Detector("red shirt") may be better here because the caption is true; it cannot help when the colour is wrong (step 2).

**Step 2, swapped colours (decisive, clean).** The same phrases, half of them with the colour exchanged for the human colour of ANOTHER boxed thing of the same type in the same picture. An image-level eye and a detector asked for the phrase both find the said colour somewhere. The attention at the step before the colour is identical in both versions. Each rival gives "is the said colour true here?"; AUROC true/swapped.
Expect: whole picture ~.5, detector(noun) ~.6, Look .65-.75, human box .9. Look wins if it is above every rival with intervals above 0.

**Step 3, natural errors of the drafts.** Coloured things in B drafts; wrong by references; AUROC for the same places and reader; then blind reading. Look wins if Look - best rival > 0 with the interval above 0.

**Drop rules.** (a) Step 1 and 2 fail: Look does not know which thing; stop, say so. (b) They succeed but step 3 fails, or true misbinding is under 1% of captions: Look has a proven ability but no job in the repair loop; it goes to the report as a measurement, not as a component. (c) Only if step 3 succeeds: build Check(attribute at Look's place) and a repair, judged blind on validation against the draft (needs good > 2 x bad).

# Correction after the first run of steps 1-2 on B, before the second (09:2x)
Seen: step 1 as expected against detector(noun) (+21 points), tie with detector("red shirt"). Step 2: colour step AUROC .697; noun step .896, **but that number is not valid**: the noun step comes after the colour, and I used the map of the TRUE caption for the swapped one too. The true colour had already told the attention where to go. Only the colour step (same prefix) was clean.
Now: noun step of the really swapped caption ("own"), and noun step of the caption with the colour word taken out ("bare": "a man in a shirt": where does the captioner look for the shirt of THIS man?). Bare is what a Check could use.
Expect: own falls to .55-.7 (attention follows the said colour to the other thing); bare .65-.8. The rule of step 2 is then judged on colour step and bare only. Two choices of Look are tried on B, so the better one must be confirmed on validation.
Reading of 160 drafts with several people (Astra, blind): 11 S, 3 N, 0 C, 2 U. My own look at the pictures: 7 phrases in 6 captions are clear mixtures of two people (#25, 35/152, 49, 88, 126, 157), i.e. about 441 x 7/160 = 19 phrases in 3,000 drafts, ~0.6% of captions. By drop rule (b) that is already too rare for a repair step; what is left to settle is the ability.

# Step 4, one more idea, written before its result (09:4x)
Seen on B with own maps: swapped colours, Look (colour step .725, bare .733) against at most .551 for every rival; natural draft errors: no gain (.60 against .65), blind-read errors even below .5. Suspected cause: in the drafts' real errors the attention is on the thing that HAS the colour (the white helmet really is white); wrong is the person it is hung on. Word and attention err together.
So the one question left that belongs to Look: do the garment's place and the PERSON word's place lie on the same person? ("woman ... red shirt" with the attention on the woman and on somebody else's shirt.)
Score = share of the garment's box inside the person's box, both by Look; rivals: both boxes by the detector (person word, "red shirt"). Data: the 160 blind-read drafts, then the 40 drafts with the lowest score outside them, read blind mixed with nothing else.
Expect: AUROC .6-.7, precision among the 40 flagged under 30%. Drop unless AUROC > .7 with Look - detector above 0, and at least half of the 40 flagged are real errors.

# Two missing rivals, written before their result (09:4x)
Step 4 failed its first condition (AUROC .625, needed > .7), so the 40 flagged drafts are not read.
"Nothing without a place can decide the swap" was only tested against OWLv2 readers. Fairer rivals that need no place: (i) the captioner's own log-probability of the colour given the words before it; (ii) BLIP-ITM (COCO), whole picture against whole sentence, minus the sentence without the colour. Both read the whole sentence, so they can know whom it means.
Expect: (i) about .75, (ii) .65-.75. If either is >= Look (interval of Look - rival not above 0), the sentence "only Look can decide this" is false, also for swapped colours, and must not be written.

# Post hoc, after seeing the pictures of the seven clear mixtures (tmp/mix.jpg)
My "suspected cause" is only half right. In #49, 88, 126 the attention at the colour step is on the RIGHT thing (orange top, gray shirt, the ball carrier) and jumps to a thing with the said colour at the noun; in #25, 35, 152 it is on the thing that has the colour and the person is wrong; #157 unclear.
Last signal: does the attention JUMP between the colour step and the noun step (cosine of the two maps)? It needs only Look. Found on these pictures, so B's blind reads cannot confirm it; the rule is the same: AUROC > .7 on the drafts' errors in B and again on validation, otherwise dropped.
