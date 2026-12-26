from lcr import guided


def row(draft, *cl):
    return dict(draft=draft, claims=[dict(cls=c, word=w, pos=i, kind="thing", rec_att=dict(action=a, substitute=s))
                                     for i, (c, w, a, s) in enumerate(cl)])


def test_replace_keeps_prefix_number_and_article():
    r = row("a dog chases a ball on the grass", ("dog", "dog", "keep", ""), ("ball", "ball", "replace", "umbrella"))
    p = guided.plan(r)
    assert p["prefix"] == "a dog chases an umbrella" and p["banned"] == ["ball"]
    assert guided.b1(r) == "a dog chases an umbrella on the grass"
    assert guided.substitute_word("balls", "frisbee") == "frisbees"
    assert guided.substitute_word("ball", "frisbee") == "frisbee"


def test_remove_stops_before_the_word_and_b1_leaves_it():
    r = row("a dog on a bench", ("dog", "dog", "keep", ""), ("bench", "bench", "remove", ""))
    assert guided.plan(r)["prefix"] == "a dog on a"
    assert "benches" in guided.surfaces("bench")
    assert guided.b1(r) == r["draft"]


def test_nothing_contradicted_means_no_plan():
    r = row("a dog runs", ("dog", "dog", "keep", ""))
    assert guided.plan(r) is None and guided.accept(r)


def test_trace_counts_repairs_and_losses():
    r = row("a dog on a bench", ("dog", "dog", "keep", ""), ("bench", "bench", "remove", ""))
    assert guided.trace(r, "a dog in the grass", {"dog"}).tolist() == [2, 1, 1, 1, 0]
    assert guided.trace(r, "a bench", {"dog"}).tolist() == [2, 1, 0, 1, 1]


def test_random_control_changes_exactly_n_images_and_only_eligible_claims():
    import numpy as np
    rows = [dict(row("a dog on a bench", ("dog", "dog", "keep", ""), ("bench", "bench", "keep", "")), id=str(i)) for i in range(9)]
    seen = []
    def regenerate(iid, plan):
        seen.append(plan["banned"]); return "a cat" if iid != "3" else "a dog on a bench"
    out = guided.random_control(rows, lambda r, c: c["cls"] == "bench", 5, np.random.default_rng(0), regenerate)
    assert len(out) == 5 and "3" not in out and all(b == ["bench"] for b in seen)
    assert all(c["rec_att"]["action"] == "keep" for r in rows for c in r["claims"])
