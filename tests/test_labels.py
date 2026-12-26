import json
import zipfile

from lcr import chair, labels

M = chair.Chair(["dining table, table, desk", "dog, puppy", "cup, mug"])


def test_lvis_absence_needs_every_member_category(tmp_path):
    d = dict(categories=[dict(id=1, name="dining_table"), dict(id=2, name="desk"), dict(id=3, name="mug"), dict(id=4, name="dog")],
             images=[dict(id=7, neg_category_ids=[1, 4]), dict(id=8, neg_category_ids=[1, 2]), dict(id=9, neg_category_ids=[])],
             annotations=[dict(image_id=7, segmentation=[[1.0, 2.0], [3.0]], category_id=3), dict(category_id=4, image_id=9, segmentation=[[1.0]])])
    with zipfile.ZipFile(tmp_path / "l.zip", "w") as z:
        z.writestr("l.json", json.dumps(d))
    out = labels.from_lvis(M, labels.lvis_json(tmp_path / "l.zip"), {7, 8})
    assert out == {7: dict(pos={"cup"}, neg={"dog"}), 8: dict(pos=set(), neg={"dining table"})}


def test_visual_genome_names_follow_chair_synonyms():
    objects = [dict(image_id=1, objects=[dict(names=["white table"]), dict(names=["dogs", "sky"])]), dict(image_id=2, objects=[dict(names=["mug"])])]
    assert labels.from_vg(M, objects, {1: 70}, {70}) == {70: {"dining table", "dog"}}


def test_states():
    e = dict(pos=["dog"], neg=["cup"])
    assert [labels.state(c, e) for c in ("dog", "cup", "dining table")] == list(labels.STATES)
