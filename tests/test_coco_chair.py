"""COCO CHAIR evaluation: metric rules, split plumbing, stages and statistics on synthetic data (no model, no network)."""
import hashlib
import importlib.util
import json

import numpy as np
import pytest
from PIL import Image

from lcr import cache, coco, config, data
from lcr.chair import Chair

SYN = """person, man, woman, people, child, baby, passenger
bicycle, bike
motorcycle, scooter,  motor bike, motor cycle, motorbike
airplane, plane, jet
bus, minibus
train, locomotive
bench, pew
cat, kitten
dog, puppy
bear, panda
elephant
tie, bow, bow tie
sports ball, ball
wine glass
cup
knife
hot dog
chair, seat, stool
dining table, table, desk
toilet, urinal
cell phone, phone, iPhone
teddy bear, teddybear
vase""".splitlines()
CH = Chair(SYN)


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("coco_chair_script", config.ROOT / "scripts" / "55_coco_chair.py")
    import sys
    sys.path.insert(0, str(config.ROOT / "scripts"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Four test images in two shards of two and one dev shard, with every output directory redirected to tmp_path."""
    monkeypatch.setattr(coco, "SHARD", 2)
    monkeypatch.setattr(coco, "SHARDS", dict(test=2, dev=1))
    monkeypatch.setattr(coco, "ROOT", tmp_path / "coco")
    monkeypatch.setattr(coco, "IMAGES", tmp_path / "coco" / "val2014")
    monkeypatch.setattr(config, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    for name in ("num_images", "load_image", "references"):
        monkeypatch.setattr(data, name, getattr(data, name))              # undo register() after the test
    objects = [["dog"], ["cat", "person"], ["bus"], []]
    caps = [["a dog runs"] * 5, ["a cat and a man"] * 5, ["a red bus"] * 5, ["a vase on a table"] * 6]
    rows = [dict(image_id=i, file=f"{i}.png", captions=c, objects=o, width=8, height=6, in_vg=i < 2, in_lvis_val=i % 2 == 0)
            for i, (o, c) in enumerate(zip(objects, caps))]
    dev = [dict(rows[3], image_id=10, file="3.png"), dict(rows[0], image_id=11, file="0.png")]
    coco.IMAGES.mkdir(parents=True)
    for i in range(4):
        Image.new("L", (8, 6), 10 * i).save(coco.IMAGES / f"{i}.png")
    monkeypatch.setattr(coco, "manifest", lambda part="test": dict(test=rows, dev=dev)[part])
    coco.register()
    return rows


# ---------------------------------------------------------------------------------------------------------- metric
@pytest.mark.parametrize("caption,expected", [
    ("a hot dog on a plate", ["hot dog"]),
    ("two hot dogs", ["hot dog"]),
    ("a dog wearing a hat", ["dog"]),
    ("a teddy bear on a bench", ["teddy bear", "bench"]),
    ("a bear", ["bear"]),
    ("the toilet seat is up", ["toilet"]),
    ("the seat of a toilet", ["toilet"]),
    ("a cat on a seat", ["cat", "chair"]),
    ("a baby elephant and a baby", ["elephant", "person"]),
    ("a passenger train and a passenger", ["train", "person"]),
    ("a man in a bow tie", ["person", "tie"]),
    ("wine glasses on a dining table", ["wine glass", "dining table"]),
    ("a motor bike", ["motorcycle"]),
    ("a train track", []),
    ("buses, busses and a bus", ["bus"] * 3),
    ("Men, women, children and people with knives", ["person"] * 4 + ["knife"]),
    ("an iPhone", ["cell phone"]),
    ("two vases", ["vase"]),
    ("", []),
])
def test_mentions(caption, expected):
    assert CH.mentions(caption) == expected


def test_ground_truth_is_the_union_and_counts_repeated_mentions():
    truth = CH.ground_truth(["dog", "dining table"], ["a puppy beside a cup"])
    assert truth == {"dog", "dining table", "cup"}
    # dog, cat, cat: two hallucinated mentions, one hallucinating caption, one of three objects recalled
    assert CH.counts("a dog, a cat and a kitten", truth) == [3, 2, 1, 3, 1]
    assert CH.counts("nothing here", truth) == [0, 0, 0, 3, 0]


@pytest.mark.skipif(not (coco.ROOT / "chair_synonyms.txt").exists(), reason="run 55_coco_chair.py prepare first")
def test_the_authors_list_has_the_80_coco_classes():
    real = Chair.load(coco.ROOT / "chair_synonyms.txt")
    assert len(real.classes) == 80
    assert real.mentions("a hot dog, a teddy bear and a toilet seat") == ["hot dog", "teddy bear", "toilet"]


# ----------------------------------------------------------------------------------------------------------- split
def test_split_is_routed_and_flickr_calls_are_untouched(world, monkeypatch):
    assert data.ids("coco1") == ["coco1_0000", "coco1_0001"]
    assert data.references("coco1_0001") == ["a vase on a table"] * 6
    assert data.load_image("coco0_0001").mode == "RGB" and data.load_image("coco0_0001").getpixel((0, 0)) == (10,) * 3
    assert cache.blip_path("coco1").name == "coco1.f16.npy" and cache.owl_path("coco1").name == "coco1.npz"
    assert data.ids("cocodev0") == ["cocodev0_0000", "cocodev0_0001"] and data.references("cocodev0_0001") == ["a dog runs"] * 5
    assert cache.blip_path("cocodev0").name == "cocodev0.f16.npy"
    assert coco.locate("cocodev0") == ("dev", 0) and coco.locate("cocodev1") is None and coco.locate("train") is None
    before = data.num_images
    coco.register()
    assert data.num_images is before
    monkeypatch.setattr(data, "_frame", lambda split: [split] * 7)
    assert data.num_images("train") == 7
    with pytest.raises(KeyError):
        coco.row("coco0_0002")


def test_order_is_fixed_and_the_subset_is_a_prefix():
    ids = list(range(100, 300))
    a = coco.fixed_order(ids)
    assert a == coco.fixed_order(ids[::-1]) and sorted(a) == ids and a != ids


MANIFESTS = [coco.manifest_path(p) for p in coco.PREFIX]


@pytest.mark.skipif(not all(p.exists() for p in MANIFESTS), reason="run 55_coco_chair.py prepare for all splits first")
def test_real_manifests_are_disjoint_and_test_is_unchanged(script):
    test, dev, fit = (cache.load_json(p)["images"] for p in MANIFESTS)
    f = {r["image_id"] for r in fit}
    assert len(fit) == len(f) == 3000 and not f & {r["image_id"] for r in test + dev}
    a, b = {r["image_id"] for r in test}, {r["image_id"] for r in dev}
    assert (len(test), len(a), len(dev), len(b)) == (5000, 5000, 2000, 2000) and not a & b
    # the shards defined on 2026-12-23 before dev existed
    order = hashlib.sha256(",".join(str(r["image_id"]) for r in test).encode()).hexdigest()
    assert order == "284368b13db21521cf95fe461f14825886905aec99b4ef9d021f67d7c7cbf121"
    with pytest.raises(ValueError, match="1 dev images"):
        script.check_disjoint(dev + test[:1], [dict(image=r["file"]) for r in test])


def test_instances_drops_only_the_polygons(script, tmp_path, monkeypatch):
    monkeypatch.setattr(coco, "ROOT", tmp_path)
    ann = [dict(segmentation=[[1.5, 2], [3, 4]], area=1, image_id=7, bbox=[1, 2, 3, 4], category_id=18),
           dict(segmentation=dict(counts=[1, 2], size=[3, 4]), iscrowd=1, image_id=8, bbox=[0, 0, 1, 1], category_id=1)]
    (tmp_path / "instances_val2014.json").write_text(json.dumps(dict(annotations=ann)))
    assert script.instances()["annotations"] == [{k: v for k, v in x.items() if k != "segmentation"} for x in ann]


def test_manifest_from_annotations(script):
    k = [dict(image=f"val2014/COCO_val2014_{i:012d}.jpg", caption=["a dog"]) for i in (7, 9)]
    inst = dict(categories=[dict(id=18, name="dog"), dict(id=1, name="person")],
                images=[dict(id=i, width=5, height=4) for i in (7, 8, 9)],
                annotations=[dict(image_id=i, category_id=c) for i, c in ((7, 18), (7, 18), (7, 1), (8, 1))])
    m = {r["image_id"]: r for r in script.build_manifest(k, inst, {9}, {7})}
    assert m[7]["objects"] == ["dog", "person"] and m[9]["objects"] == [] and set(m) == {7, 9}
    assert (m[7]["in_vg"], m[7]["in_lvis_val"], m[9]["in_vg"], m[9]["in_lvis_val"]) == (False, True, True, False)


def test_download_rejects_a_changed_file(script, tmp_path):
    src = tmp_path / "src"; src.write_text("x")
    with pytest.raises(IOError):
        script.download(src.as_uri(), tmp_path / "out", "0" * 64)
    assert not (tmp_path / "out").exists()


# ---------------------------------------------------------------------------------------------------------- stages
def test_features_stage_fills_only_coco_caches(script, world, monkeypatch):
    import torch
    from types import SimpleNamespace
    from lcr import captioner, check

    class Blip:
        def encode_images(self, imgs):
            return torch.stack([torch.full((577, 768), float(np.asarray(i)[0, 0, 0])) for i in imgs])

    class Owl:
        def proposals(self, imgs):
            return [dict(boxes=np.full((2, 4), .5), objectness=np.ones(2), embeds=np.ones((2, 512)), shift=np.zeros(2),
                         scale=np.full(2, np.asarray(i)[0, 0, 0])) for i in imgs]
    monkeypatch.setattr(captioner, "Captioner", Blip)
    monkeypatch.setattr(check, "Detector", Owl)
    script.features(SimpleNamespace(splits=["coco0", "coco1"], what=["blip", "owl"]))
    assert cache.open_blip("coco1")[1, 0, 0] == 30
    owl = cache.OwlCache("coco1")
    assert owl[0]["scale"].tolist() == [20, 20] and owl.size(0) == (8, 6)
    assert sorted(p.name for p in config.CACHE.rglob("*") if p.is_file()) == [
        "coco0.f16.npy", "coco0.npz", "coco1.f16.npy", "coco1.npz"]


def claim(cls, action="keep", sub="", margin=5.0, pos=2):
    return dict(cls=cls, word=cls, kind="thing", pos=pos,
                rec_att=dict(action=action, substitute=sub, s_image_veto=margin, tau_claim=0.0))


def test_guided_systems_accept_only_rechecked_captions(script):
    # p(supported) grows with the detector margin only
    model = dict(mu=[0] * 4, sd=[1] * 4, w=[0, 1, 0, 0, 0])
    s = dict(lp=0., vis_gain=0., entropy=0.)
    rows = [dict(id="a", draft="a ball on grass", claims=[claim("ball", "replace", "frisbee", -3)]),
            dict(id="b", draft="a dog runs", claims=[claim("dog", "remove", "", 3)]),        # S4 acts, arbiter does not
            dict(id="c", draft="a cat sits", claims=[claim("cat", "keep", "", -3)]),         # only LCR-A+ acts
            dict(id="d", draft="a boy", claims=[])]
    sig = {r["id"]: {c["cls"]: s for c in r["claims"]} for r in rows}
    calls = []

    def regenerate(i, p):
        calls.append(i)
        return f"new {i}"

    def recheck(batch):
        return [dict(id=i, claims=[claim("dog", "remove")] if i == "b" else []) for i in batch]
    out = script.guided_systems(rows, sig, model, regenerate, recheck)
    assert set(out) == set(script.GUIDED) and sorted(calls[:3]) == ["a", "b", "c"]       # shared proposals made once; LCR-R follows
    assert out["B1"][0]["a"] == "a frisbee on grass"
    assert out["LCR-G"][0] == dict(a="new a", b="a dog runs", c="a cat sits", d="a boy") and out["LCR-G"][1:] == (2, 1)
    assert out["LCR-A"][1:] == (1, 1) and out["LCR-Aplus"][0]["c"] == "new c" and out["LCR-Aplus"][1:] == (2, 2)


# ----------------------------------------------------------------------------------------------------------- score
def test_bootstrap_is_paired_and_matches_a_direct_computation(script):
    rng = np.random.default_rng(0)
    base = np.c_[rng.random(300), np.full(300, 2), rng.integers(0, 2, 300), np.zeros((300, 1)), np.full(300, 3),
                 np.ones(300), np.zeros((300, 5))].astype(float)
    base[:, 3] = base[:, 2] > 0
    other = base.copy(); other[:, 0] += .1                                  # constant gain: a paired CI has no width
    t = script.table(dict(B0=base, X=other), ["B0"], n_boot=200)
    d = t["X"]["vs_B0"]["CIDEr"]
    assert d["diff"] == pytest.approx(.1) and d["ci95"] == pytest.approx([.1, .1])
    assert t["B0"]["CHAIR_i"] == pytest.approx(100 * base[:, 2].sum() / 600)
    w = np.random.default_rng(config.SEED).multinomial(300, np.full(300, 1 / 300), size=200)
    direct = [100 * (r * base[:, 2]).sum() / (r * base[:, 1]).sum() for r in w]
    assert t["B0"]["ci95"]["CHAIR_i"] == pytest.approx(np.quantile(direct, [.025, .975]).tolist())


@pytest.fixture
def scored(script, world, monkeypatch):
    """Runs the real command line of `score`; returns (run, save)."""
    import sys
    monkeypatch.setattr(script, "P", config.CACHE / "pipeline")
    monkeypatch.setattr(script, "TRUST", config.RESULTS / "retell_trust.json")
    script.TRUST.parent.mkdir(parents=True); script.TRUST.write_text("{}")
    (coco.ROOT / "chair_synonyms.txt").write_text("\n".join(SYN))

    def run(*argv):
        monkeypatch.setattr(sys, "argv", ["55", *argv])
        script.main()

    def save(split, name, caps):
        cache.save_json(dict(system=name, captions=dict(zip(data.ids(split), caps))), script.output_path(split, name))
    return run, save


def test_score_stage_end_to_end(scored):
    run, save = scored
    drafts = [["a dog with a ball", "a cat"], ["a bus", "a vase and a cup"]]
    fixed = [["a dog", "a cat"], ["a bus", "a vase"]]
    for k in range(2):
        for name, caps in (("B0", drafts), ("b0plus_x_lcr4", drafts), ("ours_x_lcr4", fixed), ("LCR-R", drafts)):
            save(f"coco{k}", name, caps[k])
    # any file is a system: a new method without a bundle id; it drops the dog and invents a cat, a person and a bus
    save("coco0", "my new_method", ["a cat with a ball", "a cat and a man"]); save("coco1", "my new_method", ["a bus", "a bus"])
    save("coco0", "half", fixed[0]); save("coco0", "short", fixed[0][:1]); save("coco1", "short", fixed[1])
    (config.RESULTS / "retell_frozen.json").write_text("{}")
    run("score", "--split", "test", "--reference", "ours_x_lcr4")
    r = json.loads((config.RESULTS / "coco_chair_4.json").read_text())
    assert set(r["not_scored"]) == {"half", "short"} and "1 missing" in r["not_scored"]["short"]
    assert r["references"] == ["B0", "LCR-R", "b0plus_x_lcr4", "ours_x_lcr4"]
    t = r["groups"]["all"]["systems"]
    assert t["B0"]["CHAIR_i"] == pytest.approx(100 * 2 / 6) and t["B0"]["CHAIR_s"] == 50
    assert t["B0"]["claims_per_image"] == 1.5 and t["B0"]["recall"] == pytest.approx(100 * 4 / 6)
    assert t["ours_x_lcr4"]["CHAIR_i"] == 0 and t["ours_x_lcr4"]["changed"] == 50
    assert t["ours_x_lcr4"]["vs_B0"]["CHAIR_s"]["diff"] == t["ours_x_lcr4"]["vs_LCR-R"]["CHAIR_s"]["diff"] == -50
    assert t["b0plus_x_lcr4"]["vs_B0"]["CHAIR_i"] == dict(diff=0, ci95=[0, 0])            # identical systems: no spread
    assert t["ours_x_lcr4"]["changes"] == dict(changed=2, removed_hallucinated=2, removed_real=0, added_hallucinated=0, added_real=0)
    # images: dog -> cat (hallucinated); + man (real); unchanged; vase and cup -> bus
    assert t["my new_method"]["changes"] == dict(changed=3, removed_hallucinated=1, removed_real=2, added_hallucinated=2, added_real=1)
    assert "vs_ours_x_lcr4" in t["my new_method"]
    assert {g: x["images"] for g, x in r["groups"].items()} == dict(
        all=4, outside_visual_genome=2, in_lvis_validation=2, outside_vg_and_in_lvis_validation=1)
    # shard 0 alone, where `half` is complete
    run("score", "--split", "test", "--shards", "0")
    assert "half" in json.loads((config.RESULTS / "coco_chair_2.json").read_text())["groups"]["all"]["systems"]
    with pytest.raises(SystemExit, match="nobody"):
        run("score", "--split", "test", "--reference", "nobody")


def test_dev_scores_without_the_freeze_and_test_refuses(scored, script, monkeypatch, capsys):
    run, save = scored
    save("cocodev0", "B0", ["a vase", "a dog"]); save("coco0", "B0", ["a dog", "a cat"])
    run("score", "--split", "dev")
    r = json.loads((config.RESULTS / "coco_chair_dev_2.json").read_text())
    assert r["split"] == "dev" and r["images"] == 2
    ran = []
    monkeypatch.setattr(script, "STAGES", {s: lambda a, s=s: ran.append((s, a.splits)) for s in script.STAGES})
    for stage in ("guided", "trained", "score"):
        with pytest.raises(SystemExit):
            run(stage, "--split", "test")
        assert "retell_frozen.json" in capsys.readouterr().err
    for stage in ("prepare", "features", "records", "signals"):
        run(stage, "--split", "test")
    assert [s for s, _ in ran] == ["prepare", "features", "records", "signals"] and ran[0][1] == ["coco0", "coco1"]
    with pytest.raises(SystemExit):
        run("score", "--split", "dev", "--shards", "1")                                    # dev has one shard here
