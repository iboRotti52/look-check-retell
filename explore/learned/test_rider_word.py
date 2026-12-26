"""The thing inside the word is asked like any other; only the word changes."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import rider_word as M  # noqa: E402

P = dict.fromkeys(M.WHO, .01); BIKE = P | dict(bicycle=.99)


def test_doubt():
    t = "A skateboarder is doing a trick on a ramp."; assert M.doubt(BIKE, t) == ("skateboarder", "bicycle") and M.doubt(BIKE | dict(skateboard=.6), t) is None and M.doubt(P, t) is None and M.doubt(P, "a man on a skateboard") is None      # there, nothing to say instead, not hidden in a word


def test_say():
    assert M.say("a skateboarder is doing a trick on a ramp.", "skateboarder", "bicycle") == "a bicyclist is doing a trick on a ramp" and M.say("a group of motorcyclists jump", "motorcyclists", "bicycle") == "a group of bicyclists jump" and M.say("a man is skiing down a hill", "skiing", "snowboard") == "a man is snowboarding down a hill" and M.say("a boy is skateboarding", "skateboarding", "bicycle") == "a boy is riding a bike"


def test_repair_leaves_the_rest():
    q = dict(a="a skier jumps.", b="a skier jumps."); assert M.repair(q, lambda i: P | dict(snowboard=.9), {"b"}) == dict(a="a snowboarder jumps", b="a skier jumps.")
