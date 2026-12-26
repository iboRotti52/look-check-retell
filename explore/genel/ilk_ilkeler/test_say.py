import say
def test_fit_and_choice():
    w = dict(dog=2., sheep=3., man=1., walking=2.); use = dict(dog=.0, sheep=.8, man=.9, walking=.5)
    assert say.fit("a man walking sheep", use, w) > say.fit("a man walking a dog", use, w); assert say.fit("a man", use, w) > 0 == say.fit("a the", use, w)
    pool = {"a man walking a dog": -.5, "a man walking sheep": -.6, "a sheep": -.1}
    assert say.choose(pool, lambda t: len(t.split()) > 2, use, w) == "a man walking sheep"; assert say.choose(pool, lambda t: False, use, w) is None; assert say.choose(pool, lambda t: "man" in t, None, w) == "a man walking a dog"
def test_unknown_word_lowers():
    w = dict(man=1., hat=2.); use = dict(man=.9, hat=.3); assert say.fit("a man zorb", use, w) < say.fit("a man", use, w)
