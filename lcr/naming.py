"""What is really there? The detector names the thing at Look's place among kinds of the same sort (protocol, "Adlandıran Retell").

Groups are COCO's supercategories (bench is added to furniture), so names outside our 169-word list (bear, skis, laptop) are available.
"""
from __future__ import annotations

import numpy as np

GROUPS = {
    "animal": "bird cat dog horse sheep cow elephant bear zebra giraffe".split(),
    "vehicle": "bicycle car motorcycle airplane bus train truck boat".split(),
    "sports": ["frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket"],
    "furniture": ["chair", "couch", "potted plant", "bed", "dining table", "toilet", "bench"],
    "kitchen": ["bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl"],
    "electronic": ["tv", "laptop", "mouse", "remote", "keyboard", "cell phone"],
    "accessory": ["backpack", "umbrella", "handbag", "tie", "suitcase"],
    "indoor": ["book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"],
}
NAMES = [n for g in GROUPS.values() for n in g]
WORD = {"sports ball": "ball", "dining table": "table", "cell phone": "phone"}      # the everyday word, for the prompt and the caption
PLURAL = {"sheep": "sheep", "bus": "buses", "couch": "couches", "bench": "benches", "skis": "skis", "scissors": "scissors", "knife": "knives", "wine glass": "wine glasses", "toothbrush": "toothbrushes", "mouse": "mice"}


def rivals(obj: str) -> list[str]:
    return [n for g in GROUPS.values() if obj in g for n in g if n != obj]


def name(scores: np.ndarray, obj: str, centre: np.ndarray) -> str | None:
    """The best other kind if it beats the claimed one at this place. scores, centre: one value per NAMES entry."""
    if not rivals(obj):
        return None
    s = scores - centre; best = max(rivals(obj), key=lambda n: s[NAMES.index(n)])
    return best if s[NAMES.index(best)] > s[NAMES.index(obj)] else None


def prefix(words: list[str], at: int, new: str) -> list[str]:
    """The draft up to the doubted noun, with the noun replaced: 'two horses graze' at 1, cow -> 'two cows'."""
    old, w = words[at], WORD.get(new, new)
    many = old.endswith("s") and not old.endswith("ss") and old not in {"bus", "skis", "scissors"}
    if many:
        w = PLURAL.get(new, w + "s")
    out = list(words[:at])
    if out and out[-1] in ("a", "an") and not many:
        out[-1] = "an" if w[0] in "aeiou" else "a"
    return out + w.split()
