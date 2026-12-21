"""Expansion packets, matched counterfactuals and deterministic evaluator fixtures."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import unittest

import numpy as np

from expansion.dataset_ext import Bank
from expansion.design_ext import DATA, T, X
from expansion.evaluation_ext import evaluate, evidence, hidden_initials, rollout_errors, summarize
from apb.observation import forward_residual


@unittest.skipUnless(DATA.exists(), "Run python -m expansion build first")
class ExtensionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = Bank()

    def key(self, label, start=2):
        return next(
            k for k, v in self.bank.tasks.items() if v["system"] == label and v["start"] == start
        )

    def test_counts_and_plans(self):
        b = self.bank
        self.assertEqual(len(b.plans), 189)
        self.assertEqual(
            Counter(t["kind"] for t in b.tasks.values()),
            {"positive": 36, "null": 36, "extra_null": 12},
        )
        self.assertEqual(
            set(b.ids("active")) | set(b.ids("extra_active")),
            {k for k, t in b.tasks.items() if t["start"] == 2},
        )
        for pid, r in b.plans.items():
            s = b.open_plan(pid)
            self.assertEqual(s.public()["budget"], int(r["budget"]))
            self.assertEqual(s.public()["noise_percent"], int(r["noise_percent"]))
            self.assertEqual(s._task["start"], int(r["start"]))

    def test_no_development_scoring_or_holdouts(self):
        s = self.bank.open(self.key("E01_P1_E01"))
        for fn, args in [
            (evaluate, (None,)),
            (evidence, ()),
            (hidden_initials, ()),
            (rollout_errors, (None,)),
        ]:
            with self.assertRaises(PermissionError):
                fn(s, *args)

    def test_all_budget_zero_packets_are_blind(self):
        for k in self.bank.ids("active") + self.bank.ids("extra_active"):
            s = self.bank.open(k, budget=10, noise=1)
            fixed = self.bank.open(k, noise=1)
            packet = s.handout()
            self.assertEqual(set(packet), {"alias", "metadata", "initial"})
            self.assertEqual(packet["metadata"], fixed.public())
            self.assertEqual(set(packet["initial"]), {"x", "t", "u"})
            np.testing.assert_array_equal(packet["initial"]["u"], fixed.initial()["u"])
            self.assertNotIn("candidates", s.public())
            with self.assertRaises(PermissionError):
                fixed.pool()
            with self.assertRaises(PermissionError):
                fixed.query(0)

    def test_independent_random_streams_and_order(self):
        key = self.key("E03_P2_linear")
        a = self.bank.open(key, noise=1, budget=2)
        b = self.bank.open(key, noise=1, budget=5, pool_seed=91)
        c = self.bank.open(key, noise=1, budget=3, observation_seed=45)
        d = self.bank.open(key, noise=1, budget=1, sensor_seed=80)
        np.testing.assert_array_equal(a.initial()["u"], d.initial()["u"])
        np.testing.assert_array_equal(a.pool(), c.pool())
        np.testing.assert_array_equal(a.pool(), d.pool())
        self.assertFalse(np.array_equal(a.pool(), b.pool()))
        self.assertFalse(np.array_equal(a.initial()["u"], c.initial()["u"]))
        n = int(np.flatnonzero((b.pool() == a.pool()[2]).all(axis=1))[0])
        b.query((n + 1) % 32)
        np.testing.assert_array_equal(a.query(2)["u"], b.query(n)["u"])

    def test_matched_truths_have_identical_acquisition_permissions(self):
        for group in ("E01", "E02", "E03"):
            cluster = group + "_P2"
            ids = [
                k for k, t in self.bank.tasks.items() if t["cluster"] == cluster and t["start"] == 2
            ]
            sessions = [self.bank.open(k, noise=1, budget=2) for k in ids]
            expected_count = 2 if group == "E02" else 1
            for s in sessions:
                np.testing.assert_array_equal(s.pool(), sessions[0].pool())
                np.testing.assert_array_equal(s.initial()["u"][0], sessions[0].initial()["u"][0])
                self.assertEqual(s.public(), sessions[0].public())
                truth = s._system["rhs"]
                r = evaluate(s, truth)
                self.assertEqual(r["unresolved_alternatives"], expected_count)
                self.assertFalse(r["certified_correct"])
                self.assertTrue(r["overclaim"])
                self.assertFalse(evaluate(s, None)["overclaim"])
                # Controlled scorer fixture: far tail, then a probe aligned with the aperture.
                peak_indices = s.pool().argmax(axis=1)
                sep = abs(peak_indices - s._columns[8])
                distance = np.minimum(sep, 256 - sep)
                s.query(int(distance.argmax()))
                self.assertFalse(evaluate(s, truth)["certified_correct"])
                s.query(int(distance.argmin()))
                self.assertTrue(evaluate(s, truth)["certified_correct"])
                self.assertEqual(evaluate(s, truth)["measured_values"], 25856)
                self.assertEqual(evidence(s, (s.queries[0],))["ambiguous"], True)

    def test_window_projection_and_refusals(self):
        s = self.bank.open(self.key("E01_P3_E01"), budget=1, offset=0)
        for invalid in (False, 1.2, "0", -1, 32):
            with self.assertRaises(ValueError):
                s.query(invalid)
        window = s.query(17)
        self.assertEqual(window["u"].shape, (8, 16))
        np.testing.assert_allclose(np.diff(window["x"]), X[1])
        self.assertLess(window["x"][0], 0)
        self.assertFalse(forward_residual(X, T, s._values[s._order[17]], window).any())
        with self.assertRaises(ValueError):
            s.query(17)
        with self.assertRaises(PermissionError):
            s.query(18)
        self.assertEqual(s.queries, (17,))
        with self.assertRaises(ValueError):
            evidence(s, (18,))

    def test_no_concurrent_overspend(self):
        s = self.bank.open(self.key("E02_P2_E02"), budget=1)

        def attempt(i):
            try:
                s.query(i)
                return True
            except PermissionError:
                return False

        with ThreadPoolExecutor(max_workers=3) as workers:
            self.assertEqual(sum(workers.map(attempt, range(5))), 1)

    def test_rollout_separation(self):
        for key in self.bank.ids("fixed") + self.bank.ids("extra_fixed"):
            if self.bank.tasks[key]["profile"] == "P1":
                continue
            s = self.bank.open(key)
            a = hidden_initials(s)
            b = hidden_initials(s, "ood_amplitude")
            self.assertGreater(abs(b).max(axis=1).min(), abs(a).max(axis=1).max())
            self.assertEqual(rollout_errors(s, s._values[36:41])["median_nmse"], 0)
            self.assertEqual(rollout_errors(s, s._values[36:41], "ood_amplitude")["valid"], 0)
            self.assertEqual(rollout_errors(s, s._values[41:], "ood_amplitude")["valid"], 5)

    def test_null_expansion_is_distinct_from_null_acceptance(self):
        k = self.key("E01_P3_heat", 0)
        s = self.bank.open(k)
        events = [
            dict(step=0, kind="propose", terms=["sin(u)"], evidence_id="demo"),
            dict(step=0, kind="activate", terms=["sin(u)"], evidence_id="demo"),
            dict(step=0, kind="use", terms=["u_xx"]),
        ]
        r = evaluate(s, s._system["rhs"], arm="Ours-Full", events=events)
        self.assertTrue(r["audit"]["null_activation"])
        self.assertFalse(r["audit"]["null_false_accept"])
        second = self.key("E01_P2_heat", 0)
        rows = summarize({k: r}, {i: self.bank.tasks[i] for i in (k, second)})
        self.assertEqual(rows[0]["counts"]["unrun"], 1)
        self.assertEqual(rows[0]["certified_correct_rate"], 0.5)
