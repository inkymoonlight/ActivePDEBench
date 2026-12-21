"""Protocol and isolation fixtures. No discovery or selection algorithms run here."""

import csv
from collections import Counter
import unittest

import numpy as np

from apb.dataset import Bank
from apb.design import DATA
from apb.evaluation import evidence, hidden_initials, rollout_errors


@unittest.skipUnless(DATA.exists(), "Full suite requires python -m apb build data")
class ExtensionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b = Bank()
        with (cls.b.root / "plans.csv").open(encoding="utf-8-sig", newline="") as src:
            cls.rows = [cls.b.plan(r["plan_id"]) for r in csv.DictReader(src)]
        cls.key = cls.b.ids("active")[0]

    def test_all_plans_open_through_trusted_entry(self):
        ids = set()
        for row in self.rows:
            self.assertNotIn(row["plan_id"], ids)
            ids.add(row["plan_id"])
            session, label = self.b.open_plan(row["plan_id"])
            self.assertIsNone(label)
            self.assertEqual(session._phase, row["phase"])
            self.assertEqual(session._budget, row["budget"])
            self.assertEqual(session._system["physics_id"], row["physics_id"])
            self.assertEqual(session._start, row["start"])
            if row["phase"] in ("source", "validation"):
                self.assertIn(row["parameter_set"], ("P1", "P2", "P3", "P4"))
                self.assertIn(row["noise_percent"], (0, 1))

    def test_zero_budget_no_preview(self):
        for key in self.b.ids("active"):
            plain = self.b.open(key, noise=1).handout()
            first = self.b.open(key, budget=10, noise=1).handout(first_only=True)
            self.assertEqual(plain["metadata"], first["metadata"])
            self.assertNotIn("pool", first)
            np.testing.assert_array_equal(plain["initial"]["u"], first["initial"]["u"])

    def test_nuisance_streams_are_separate(self):
        options = dict(budget=2, noise=1)
        default = self.b.open(self.key, **options)
        obs = self.b.open(self.key, observation_seed=1, **options)
        moved = self.b.open(self.key, sensor_seed=1, **options)
        ordered = self.b.open(self.key, pool_seed=1, **options)
        np.testing.assert_array_equal(default.pool(), obs.pool())
        np.testing.assert_array_equal(default.pool(), moved.pool())
        self.assertEqual(default.public(), obs.public())
        self.assertEqual(default.public(), ordered.public())
        self.assertFalse(np.array_equal(default.initial()["u"], obs.initial()["u"]))
        self.assertFalse(np.array_equal(default.pool(), ordered.pool()))
        for other in (ordered, moved):
            np.testing.assert_array_equal(default.initial()["u"], other.initial()["u"])
        j = int(np.flatnonzero(ordered._order == default._order[0])[0])
        np.testing.assert_array_equal(default.query(0)["u"], ordered.query(j)["u"])
        sensors = {
            tuple(self.b.open(self.key, sensor_seed=i, **options).public()["sensor_x"])
            for i in range(5)
        }
        self.assertGreater(len(sensors), 1)
        with self.assertRaises(ValueError):
            self.b.open(self.key, replicate=1, observation_seed=1)
        for field in ("sensor_seed", "observation_seed", "pool_seed"):
            with self.assertRaises(ValueError):
                self.b.open(self.key, **{field: -1})

    def test_repeats_are_not_extra_trajectories(self):
        rows = [
            r
            for r in self.rows
            if r["tier"] == "extended" and r["subset"] == "active" and r["task_id"] == self.key
        ]
        for noise in (0, 1, 5, 10):
            block = [r for r in rows if r["noise_percent"] == noise]
            self.assertEqual(len(block), 5)
            for name in ("physics_id", "trajectory_id", "sampling_seed", "sensor_seed", "pool_seed"):
                self.assertEqual(len({r[name] for r in block}), 1)
            self.assertEqual(len({r["algorithm_seed"] for r in block}), 1 if noise else 5)
            self.assertEqual(len({r["observation_seed"] for r in block}), 5 if noise else 1)
            data = {self.b.open_plan(r["plan_id"])[0].initial()["u"].tobytes() for r in block}
            self.assertEqual(len(data), 5 if noise else 1)

    def test_matched_id_ood(self):
        rows = [r for r in self.rows if r["tier"] == "generalization" and r["noise_percent"] == 1]
        groups = {}
        for r in rows:
            groups.setdefault(r["matched_item_id"], {})[r["distribution"]] = r
        self.assertEqual(len(groups), 54)
        for group in groups.values():
            base, shift = group["id"], group["ood_param"]
            self.assertNotEqual(base["physics_id"], shift["physics_id"])
            a, b = [self.b.open_plan(r["plan_id"])[0] for r in (base, shift)]
            self.assertEqual(a.public(), b.public())
            if base["subset"] == "fixed":
                np.testing.assert_array_equal(a.initial()["u"][0], b.initial()["u"][0])
                self.assertNotEqual(a._system["coefficients"], b._system["coefficients"])
                shifted = self.b.open_plan(group["ood_ic"]["plan_id"])[0]
                self.assertEqual(a._system, shifted._system)
                self.assertFalse(np.array_equal(a.initial()["u"][0], shifted.initial()["u"][0]))
                np.testing.assert_array_equal(
                    hidden_initials(a, "ood_ic"), hidden_initials(shifted, "ood_ic")
                )
            else:
                self.assertEqual(a.queries, ())

    def test_ood_ic_query_and_prediction_separation(self):
        for key in self.b.ids("generalization/ood_ic"):
            s, label = self.b.transfer(
                "generalization", "ood_ic", key, supervision="source_labelled", budget=1
            )
            self.assertIsNone(label)
            before = s.initial()["u"].copy()
            self.assertEqual(s.query(0)["u"].shape, (8, 16))
            self.assertEqual(s.queries, (0,))
            self.assertEqual(
                evidence(s, s.queries)["registered_alternatives"], int(s._group != "chaos")
            )
            hold = hidden_initials(s, "ood_ic")
            self.assertFalse(np.any((hold == before[0]).all(axis=1)))
            self.assertFalse(np.any((hold[:, None] == s.pool()).all(axis=2)))
            clean = self.b.reference(s._system["system"], shifted=True)[1:]
            self.assertEqual(rollout_errors(s, clean, "ood_ic")["median_nmse"], 0.0)
            self.assertEqual(rollout_errors(s, clean, "standard")["valid"], 0)
        with self.assertRaises(ValueError):
            hidden_initials(self.b.open(self.b.ids("sequential")[0]), "ood_ic")

    def test_all_transfer_boundaries(self):
        for split in ["generalization", *("family_ood/" + f for f in ("F1", "F2", "F3", "F4"))]:
            a = self.b.ids(split + "/source")
            v = self.b.ids(split + "/validation")
            for phase, k in (("source", a[0]), ("validation", v[0])):
                with self.assertRaises(PermissionError):
                    self.b.transfer(split, phase, k, supervision="unlabelled", noise=5)
                s, label = self.b.transfer(split, phase, k, supervision="source_labelled")
                self.assertEqual(label is not None, phase == "source")
                with self.assertRaises(PermissionError):
                    hidden_initials(s, "ood_ic")
            with self.assertRaises(PermissionError):
                self.b.transfer(
                    split,
                    "source",
                    self.b.ids("generalization/ood_ic")[0],
                    supervision="source_labelled",
                )

    def test_generalization_panels(self):
        for phase in (
            "id_ordinary",
            "id_challenge",
            "ood_param_ordinary",
            "ood_param_challenge",
            "ood_ic",
        ):
            ids = self.b.ids("generalization/" + phase)
            self.assertEqual(
                Counter(self.b.tasks[k]["family"] for k in ids), {"F1": 6, "F2": 9, "F3": 6, "F4": 6}
            )
        for k in self.b.ids("generalization/id_ordinary"):
            control = self.b.open(k, budget=2, noise=1)
            match = next(
                i
                for i in self.b.ids("generalization/ood_ic")
                if self.b.tasks[i]["physics_id"] == self.b.tasks[k]["physics_id"]
            )
            other = self.b.open(match, budget=2, noise=1)
            self.assertEqual(control.public(), other.public())
            np.testing.assert_array_equal(control.pool(), other.pool())
            np.testing.assert_array_equal(control.query(0)["u"], other.query(0)["u"])
