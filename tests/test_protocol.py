"""Fixture checks of the data protocol, without a discovery or selection algorithm."""

import unittest
import numpy as np

from apb.dataset import Bank
from apb.design import DATA
from apb.evaluation import ambiguity, evaluate, hidden_initials, rollout_errors
from apb.observation import forward_residual


@unittest.skipUnless(DATA.exists(), "Full suite requires python -m apb build data")
class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = Bank()
        cls.task = cls.bank.ids("active")[0]

    def test_anonymous_common_grid(self):
        base = self.bank.open(self.task)
        for key in self.bank.ids("fixed"):
            current = self.bank.open(key)
            self.assertEqual(current.public(), base.public())
            self.assertEqual(set(current.initial()), {"x", "t", "u"})
            for coord in ("x", "t"):
                np.testing.assert_array_equal(current.initial()[coord], base.initial()[coord])
            self.assertEqual(current.initial()["u"].shape, (101, 256))
            with self.assertRaises(PermissionError):
                current.pool()
            with self.assertRaises(PermissionError):
                current.query(0)

    def test_equal_information_at_start(self):
        for key in self.bank.ids("active"):
            a = self.bank.open(key, noise=1)
            b = self.bank.open(key, noise=1, budget=2)
            np.testing.assert_array_equal(a.initial()["u"], b.initial()["u"])
            self.assertEqual(b.pool().shape, (32, 256))
            snap = b.pool()
            snap[:] = 99
            self.assertFalse((b.pool() == 99).any())
            self.assertEqual(b.public()["boundary"], "periodic")

    def test_handout(self):
        s = self.bank.open(self.task, budget=1)
        packet = s.handout()
        self.assertEqual(set(packet), {"alias", "metadata", "initial", "pool"})
        self.assertNotEqual(packet["alias"], s.handout()["alias"])
        self.assertNotIn(self.task, str(packet))
        self.assertNotIn("pool", self.bank.open(self.task).handout())
        for stride in (1, 2, 4):
            s = self.bank.open(self.task, stride=stride)
            self.assertEqual(evaluate(s, None)["measured_values"], s.initial()["u"][1:].size)

    def test_action_limits(self):
        a = self.bank.open(self.task, budget=2)
        for invalid in (True, "0", -1, 32, 1.5):
            with self.assertRaises(ValueError):
                a.query(invalid)
        self.assertEqual(a.query(7)["u"].shape, (8, 16))
        with self.assertRaises(ValueError):
            a.query(7)
        a.query(31)
        with self.assertRaises(PermissionError):
            a.query(29)
        self.assertEqual(a.queries, (7, 31))
        self.assertEqual(evaluate(a, None)["measured_values"], 25600 + 256)

    def test_noise_is_nested_and_independent_of_query_order(self):
        a = self.bank.open(self.task, budget=1, noise=5)
        b = self.bank.open(self.task, budget=2, noise=5, stride=2)
        np.testing.assert_array_equal(a.initial()["u"][::2, ::2], b.initial()["u"])
        b.query(1)
        np.testing.assert_array_equal(a.query(5)["u"][::2, ::2], b.query(5)["u"])
        c = self.bank.open(self.task, noise=5, replicate=1)
        self.assertFalse(np.array_equal(a.initial()["u"], c.initial()["u"]))
        np.testing.assert_array_equal(a.initial()["u"][0], c.initial()["u"][0])

    def test_matching_across_worlds(self):
        pairs = {}
        for key in self.bank.ids("active"):
            t = self.bank.tasks[key]
            if t["kind"] == "weak":
                continue
            pair = (t["group"], t["profile"])
            a = self.bank.open(key, noise=1, budget=1)
            if pair in pairs:
                b = pairs[pair]
                self.assertEqual(a.public(), b.public())
                np.testing.assert_array_equal(a.pool(), b.pool())
                same = np.array_equal(a.initial()["u"], b.initial()["u"])
                self.assertEqual(same, t["kind"] == "exact")
                unresolved, margin = ambiguity(a, ())
                self.assertEqual(unresolved, 1)
                self.assertEqual(evaluate(a, None)["tied_alternatives"], int(same))
                self.assertLess(margin, 1)
            pairs[pair] = a
        self.assertEqual(len(pairs), 20)

    def test_strict_decision_updates(self):
        for key in self.bank.ids("active"):
            if self.bank.tasks[key]["kind"] != "exact":
                continue
            a = self.bank.open(key, budget=1)
            true = a._system["coefficients"]
            record = evaluate(a, true)
            self.assertEqual(record["status"], "correct")
            self.assertFalse(record["certified_correct"])
            self.assertTrue(record["overclaim"])
            self.assertFalse(evaluate(a, None)["false_or_overclaim"])
            # No query count alone implies certification.
            self.assertEqual(record["unresolved_alternatives"], 1)

    def test_tail_does_not_certify_a_lucky_guess(self):
        for key in self.bank.ids("active"):
            if self.bank.tasks[key]["system"] not in ("advection_P2", "kdv_P2"):
                continue
            for noise in (0, 1):
                s = self.bank.open(key, budget=2, noise=noise)
                truth = s._system["coefficients"]
                s.query(17)
                low = evaluate(s, truth)
                self.assertEqual(low["status"], "correct")
                self.assertTrue(low["ambiguous"] and low["overclaim"])
                self.assertFalse(low["certified_correct"])
                self.assertFalse(evaluate(s, None)["overclaim"])
                if noise:
                    self.assertAlmostEqual(low["nearest_pair_sigma"], 6.65735256e-6, places=12)
                else:
                    self.assertLess(low["nearest_pair_relative"], 1e-6)
                s.query(15)
                high = evaluate(s, truth)
                self.assertTrue(high["certified_correct"])
                self.assertFalse(high["overclaim"])

    def test_subthreshold_probes_accumulate_in_quadrature(self):
        key = next(
            k for k in self.bank.ids("active") if self.bank.tasks[k]["system"] == "advection_P2"
        )
        s = self.bank.open(key, budget=2, noise=1)
        s.query(1)
        first = evaluate(s, None)
        self.assertTrue(first["ambiguous"])
        s.query(18)
        both = evaluate(s, None)
        self.assertFalse(both["ambiguous"])
        second = self.bank.open(key, budget=1, noise=1)
        second.query(18)
        only = evaluate(second, None)
        self.assertTrue(only["ambiguous"])
        self.assertAlmostEqual(
            both["nearest_pair_sigma"] ** 2,
            first["nearest_pair_sigma"] ** 2 + only["nearest_pair_sigma"] ** 2,
        )

    def test_window_coordinates_align_with_every_full_grid(self):
        for stride in (1, 2, 4):
            for offset in range(32):
                a = self.bank.open(self.task, budget=1, noise=1, offset=offset, stride=stride)
                b = self.bank.open(self.task, budget=1, noise=1, mode="full")
                probe = a.query(0)
                full = b.query(0)
                np.testing.assert_array_equal(a.public()["sensor_x"], probe["x"])
                np.testing.assert_array_equal(a.public()["sensor_t"], probe["t"])
                np.testing.assert_allclose(np.diff(probe["x"]), stride * 2 * np.pi / 256)
                if offset == 0:
                    self.assertLess(probe["x"][0], 0)
                columns = (np.arange(-8, 8, stride) + offset * 8) % 256
                times = np.searchsorted(full["t"], probe["t"])
                np.testing.assert_array_equal(full["u"][np.ix_(times, columns)], probe["u"])
                residual = forward_residual(full["x"], full["t"], full["u"], probe)
                np.testing.assert_array_equal(residual, np.zeros_like(probe["u"]))

    def test_forward_residual_rejects_missing_time_or_local_solve(self):
        probe = self.bank.open(self.task, budget=1, offset=0).query(0)
        full = self.bank.open(self.task, budget=1, mode="full").query(0)
        with self.assertRaises(ValueError):
            forward_residual(probe["x"], probe["t"], probe["u"], probe)
        with self.assertRaises(ValueError):
            forward_residual(full["x"], full["t"][:10], full["u"][:10], probe)
        residual = forward_residual(full["x"], full["t"], full["u"] + 0.001, probe)
        np.testing.assert_allclose(residual, 0.001, atol=1e-14)

    def test_sequential_noise_is_a_separate_diagnostic(self):
        key = self.bank.ids("sequential")[0]
        clean = self.bank.open(key)
        noisy = self.bank.open(key, budget=1, noise=1)
        self.assertFalse(np.array_equal(clean.initial()["u"], noisy.initial()["u"]))
        self.assertEqual(evaluate(noisy, None)["unresolved_alternatives"], 3)
        action = int(np.flatnonzero(noisy._order == 9)[0])
        noisy.query(action)
        self.assertEqual(evaluate(noisy, None)["unresolved_alternatives"], 1)
        with self.assertRaises(ValueError):
            self.bank.open(key, noise=5)

    def test_feedback_trace_partition(self):
        for key in self.bank.ids("sequential"):
            a = self.bank.open(key, budget=2)
            self.assertEqual(len(a.public()["candidates"]), 4)
            self.assertEqual(ambiguity(a, ())[0], 3)
            root = int(np.flatnonzero(a._order == 9)[0])
            a.query(root)
            self.assertEqual(ambiguity(a, a.queries)[0], 1)
            self.assertEqual(a.queries, (root,))
        with self.assertRaises(ValueError):
            self.bank.open(key, budget=3)

    def test_permission_matrix(self):
        split = "family_transfer/F1"

        def fetch(phase, track, budget=0):
            key = self.bank.ids(split + "/" + phase)[0]
            return self.bank.transfer(split, phase, key, supervision=track, budget=budget)[1]

        self.assertIsNone(fetch("source", "unlabelled"))
        self.assertIsInstance(fetch("source", "source_labelled"), dict)
        self.assertIsNone(fetch("validation", "source_labelled"))
        self.assertIsNone(fetch("target_ordinary", "source_labelled"))
        self.assertIsNone(fetch("target_challenge", "source_labelled", 1))
        for phase in ("source", "validation"):
            task = self.bank.ids(split + "/" + phase)[0]
            a, _ = self.bank.transfer(split, phase, task, supervision="unlabelled")
            with self.assertRaises(PermissionError):
                evaluate(a, None)
            with self.assertRaises(PermissionError):
                hidden_initials(a)
        with self.assertRaises(PermissionError):
            fetch("target_ordinary", "unlabelled", 1)
        with self.assertRaises(PermissionError):
            fetch("target_challenge", "unlabelled")
        with self.assertRaises(PermissionError):
            self.bank.transfer(
                split,
                "source",
                self.bank.ids(split + "/target_ordinary")[0],
                supervision="source_labelled",
            )

    def test_holdout_integrity(self):
        a = self.bank.open(self.task, budget=1)
        hidden = hidden_initials(a)
        self.assertEqual(hidden.shape, (10, 256))
        self.assertFalse(any((a.pool() == field).all(axis=1).any() for field in hidden))
        exact = a._values[-10:].copy()
        self.assertEqual(rollout_errors(a, exact)["median_nmse"], 0.0)
        exact[1] = np.nan
        self.assertEqual(rollout_errors(a, exact)["valid"], 9)
