"""Pure CPU tests; no dataset or model required."""
import copy
import tempfile
import unittest
from pathlib import Path

from lcr import record_migration as m


def example():
    rec = dict(verdict="supported", action="keep", substitute="", reason="claim_present", alt="",
               s_claim=1.6, region_indices=[0, 1], region_weights=[.5, .5],
               region=0, box=[0., 0., .5, .5], excess=.1, s_alt=0.)
    return [dict(id="train_0001", draft="a dog", claims=[dict(cls="dog", word="dog", kind="thing", rec_att=rec)])]


def record(rows):
    return rows[0]["claims"][0]["rec_att"]


def example_key():
    return dict(items=[dict(item="pilot_b-0000", image="train_0001", caption="a dog")],
                focus=[dict(id="train_0001", claim_index=0, cls="dog", word="dog", kind="thing",
                            item="pilot_b-0000", stratum="random", s4_action="keep", substitute="")])


class MigrationTests(unittest.TestCase):
    def test_display_and_small_rounding(self):
        old = example()
        new = copy.deepcopy(old)
        record(new).update(region=1, box=[.1,.1,.4,.4], excess=.2, s_claim=1.600001)
        r = m.compare_records(old, new)
        self.assertTrue(r["decisions_identical"])
        self.assertEqual(r["numeric_rounding_fields"], {"s_claim": 1})
        self.assertEqual(r["changed_display_fields"]["keep:region"], 1)
        self.assertEqual(record(old)["region"], 0)

    def test_no_action_or_candidate_drift(self):
        old = example()
        new = copy.deepcopy(old)
        record(new).update(action="remove", verdict="contradicted", region_indices=[1,0], s_claim=1.7)
        r = m.compare_records(old,new)
        self.assertFalse(r["decisions_identical"])
        self.assertEqual(set(r["blocking_fields"]), {"action", "verdict", "region_indices", "s_claim"})

    def test_claim_identity_and_shape(self):
        old = example()
        new = copy.deepcopy(old)
        new[0]["claims"][0]["word"] = "cat"
        with self.assertRaises(ValueError): m.compare_records(old,new)
        with self.assertRaises(ValueError): m.compare_records(old,[])

    def test_report_tied_to_exact_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.json"
            path.write_text("old")
            sha = m.file_sha256(path)
            report = dict(mode="check4", records_sha256=sha, bundle_id="S4",
                          all_region_scores_independently_checked=True,
                          all_stored_verdicts_preserved=True, witness_contract_checked=1)
            self.assertTrue(m.verified_s4(report, sha, "S4"))
            path.write_text("new")
            self.assertFalse(m.verified_s4(report,m.file_sha256(path),"S4"))
            self.assertFalse(m.verified_s4(report,sha,"S2"))
            self.assertFalse(m.verified_s4({},sha,"S4"))

    def test_rebind_historical_pilot(self):
        rows = example()
        record(rows).update(region=1, box=[.1,.1,.4,.4])
        scored = [dict(id="train_0001", claim_index=0, cls="dog", stratum="random",
                       s4_action="keep", substitute="", label="correct", look_region=0)]
        new = m.refresh_pilot_witnesses(example_key(), scored, rows)
        self.assertEqual(new[0]["look_region"], 1)
        self.assertEqual(new[0]["label"], "correct")
        self.assertEqual(scored[0]["look_region"], 0)

    def test_rebind_refuses_decision_drift_even_unlabelled(self):
        rows = example()
        record(rows)["action"] = "remove"
        with self.assertRaisesRegex(ValueError,"decision drift"):
            m.refresh_pilot_witnesses(example_key(), [], rows)

    def test_rebind_refuses_caption_drift(self):
        rows = example()
        rows[0]["draft"] = "a cat"
        with self.assertRaisesRegex(ValueError,"caption drift"):
            m.refresh_pilot_witnesses(example_key(), [], rows)

if __name__ == "__main__":
    unittest.main()
