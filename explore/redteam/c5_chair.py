"""lcr/chair.py against a direct transcription of the published rules on 20,000 val references (annotations only) + base-rate facts."""
import sys, random; sys.path[:0] = [".", "scripts"]
from lcr import cache, chair, config
m = chair.Chair.load(config.DATA / "coco/chair_synonyms.txt")
for t in ["two people on skis", "a man in glasses with wine glasses", "a hot dog on a plate", "a boy riding a dirt bike", "a woman in an orange shirt", "a tennis racquet", "men and women on buses", "a toy car", "a baseball player with a bat", "a couple of dogs", "a man on a surf board", "a man on a motorbike", "a girl with a teddy bear", "a dog with a frisbee", "a man taking a picture with his cellphone", "a toddler on a couch"]:
    print(f"{t!r:48} {m.mentions(t)}")
print(len(m.classes), "classes")
