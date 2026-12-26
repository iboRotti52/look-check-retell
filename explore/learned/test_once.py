from once import once

SAME = ["a man and a woman on a bed", "a man and a man in a hat", "a train goes on and on", "a cat and a cat play together.", "a toothbrush and toothbrush holder in a bathroom", "a bathroom with a toilet and toilet paper", "a laptop and a laptop computer on a desk", "a brown horse and a brown horse are walking in a field", "", "and", "two men and two women", "a red car and a blue car"]
CHANGED = {"a closeup of a pizza with mushrooms and mushrooms on it": "a closeup of a pizza with mushrooms on it", "a kitchen with a refrigerator and a refrigerator .": "a kitchen with a refrigerator .", "a table with a bowl of chips and a bowl of chips.": "a table with a bowl of chips.", "a suitcase and a suitcase on the floor next to a bed .": "a suitcase on the floor next to a bed .", "a plate of food with eggs, sausages, and sausages.": "a plate of food with eggs and sausages.",
           "a hairbrush, a hairbrush, and a hairbrush on a white surface.": "a hairbrush on a white surface.", "a red stop sign with the words hard cable and hard cable on it": "a red stop sign with the words hard cable on it"}


def test_left_alone():
    assert [once(t) for t in SAME] == SAME


def test_second_mention_goes():
    for a, b in CHANGED.items():
        assert once(a) == b and once(b) == b
