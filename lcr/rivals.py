"""Which kind of thing is it? The claimed class against look-alike classes at the place the word came from.

Groups follow COCO's supercategories, written before any result (protocol, "Rakip farkı sinyali").
"""
import numpy as np

from .vocab import CLASSES

GROUPS = [g.split() for g in (
    "dog horse bird duck cat cow sheep goat fish camel elephant",
    "bicycle motorcycle scooter unicycle car truck bus train boat canoe kayak raft cart airplane",
    "ball frisbee kite balloon",
    "skateboard snowboard surfboard ski sled bat racket stick",
    "chair bench couch bed table",
    "cup bottle bowl glass plate bucket",
    "phone camera book newspaper microphone",
    "backpack bag box",
)]
RIVALS = {c: [CLASSES.index(k) for k in g if k != c and k in CLASSES] for g in GROUPS for c in g if c in CLASSES}


def difference(scores: np.ndarray, cls: str, centre: np.ndarray) -> float:
    """Centred score of the claim minus that of its best rival; nan where the class has no rivals."""
    if cls not in RIVALS:
        return float("nan")
    s = scores - centre
    return float(s[CLASSES.index(cls)] - s[RIVALS[cls]].max())
