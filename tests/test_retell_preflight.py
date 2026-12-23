import unittest

from lcr.retell_preflight import split_verified_rows


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(id="train_0001", bundle_id="s4", evidence_partition="all_B"),
                     dict(id="train_0002", bundle_id="s4", evidence_partition="all_B")]
        self.ids = [row["id"] for row in self.rows]
        self.partition = lambda iid: "fit" if iid == self.ids[0] else "cal"

    def split(self, rows):
        return split_verified_rows(rows, self.ids, "s4", self.partition)

    def test_all_b_split(self):
        fit, cal = self.split(self.rows)
        self.assertEqual([r["id"] for r in fit], self.ids[:1])
        self.assertEqual([r["id"] for r in cal], self.ids[1:])

    def test_wrong_membership(self):
        with self.assertRaises(ValueError):
            self.split(self.rows[:1])
        with self.assertRaises(ValueError):
            self.split([self.rows[0], self.rows[0]])

    def test_bundle_drift(self):
        with self.assertRaises(ValueError):
            self.split([self.rows[0], dict(self.rows[1], bundle_id="old")])

    def test_empty_cal(self):
        with self.assertRaises(ValueError):
            split_verified_rows(self.rows, self.ids, "s4", lambda _: "fit")


if __name__ == "__main__":
    unittest.main()
