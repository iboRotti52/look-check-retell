"""Which words of a caption are a claim about a thing."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import thing_exam as M  # noqa: E402
from lcr import chair, coco  # noqa: E402

metric = chair.Chair.load(coco.ROOT / "chair_synonyms.txt"); lex = {w: {w} for w in ("glass", "plate", "shirt", "camera", "straw", "roll", "pen", "hat", "box", "toy")}


def test_only_a_noun_of_its_own_is_a_claim():
    q = lambda t: set(M.things(t, metric, lex))
    assert q("a man in a red shirt holds a plate") == {"shirt", "plate"} and q("a woman with a hat is holding a camera") == {"hat", "camera"}
    for t in ("a glass vase on a table", "a player slides to home plate", "people under straw umbrellas", "a roll of toilet paper", "a sheep in a pen", "a dog looks at the camera", "a yellow box truck"):
        assert not q(t), t
