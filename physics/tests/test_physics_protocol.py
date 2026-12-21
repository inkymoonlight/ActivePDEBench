"""Synthetic fixtures and tests over a regenerated bank. No discovery methods."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

import numpy as np

from physics import one, two
from physics.dataset import Bank
from physics.design import DEFAULT, CATALOG, CONFIG, NEW, build, registry, transfer_rows
from physics.evaluation import evaluate, hidden_initials, rollout_errors, summarize
from physics.transfer import bridge


class RegistryTests(unittest.TestCase):
    def test_counts_and_roles(self):
        self.assertEqual([r["id"] for r in CATALOG], list(range(1, 21)))
        self.assertEqual([r["key"] for r in CATALOG[12:]], list(one.LAWS + two.LAWS))
        self.assertEqual([r["counterpart_1d"] for r in CATALOG if "counterpart_1d" in r], [5, 13, 14])
        systems, tasks, trajectories, plans = registry()
        self.assertEqual(
            (len(systems), len(tasks), len(trajectories), len(plans)), (36, 120, 1188, 252)
        )
        self.assertEqual(len({t["preparation_id"] for t in trajectories}), 573)
        self.assertFalse(any(r["reserve"] for r in plans))
        self.assertEqual(len({r["plan_id"] for r in plans}), len(plans))
        self.assertEqual(
            Counter((r["split"], r["dimension"]) for r in plans),
            {("fixed", 1): 144, ("active", 1): 72, ("fixed", 2): 36},
        )
        self.assertTrue(all(r["dimension"] == 1 or not r["budget"] for r in plans))
        self.assertEqual(
            Counter(r["phase"] for r in transfer_rows(plans)),
            dict(source=8, target_1d=16, target_2d=16),
        )
        self.assertEqual(len(NEW), 8)

    def test_common_amplitude_law_on_ordinary_and_hidden_1d_fields(self):
        for law in one.LAWS:
            for p in range(3):
                u = one.prepare(law, p)[[0, 1, *range(36, 46)]]
                np.testing.assert_allclose(u.mean(-1), 0.31, atol=1e-13, rtol=0)
                amps = 2 * abs(np.fft.rfft(u, norm="forward")[:, 1:])
                np.testing.assert_allclose(amps.sum(axis=1), 0.30, atol=1e-12, rtol=0)

    def test_existing_path_protected(self):
        with TemporaryDirectory() as temp:
            with self.assertRaises(FileExistsError):
                build(temp)


@unittest.skipUnless((DEFAULT / "data" / "checksums.json").exists(), "Run python -m physics build")
class SessionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = Bank()

    def active(self):
        return self.bank.open_plan(self.bank.ids(split="active")[0])

    def test_claim_gate_prefix_and_noise(self):
        s = self.active()
        packet = s.handout()
        self.assertEqual(set(packet), {"alias", "initial", "metadata"})
        self.assertEqual(set(packet["metadata"]), {"period", "boundary", "noise_percent", "budget"})
        self.assertEqual(packet["metadata"]["budget"], 0)
        before = packet["initial"]["u"].copy()
        packet["initial"]["u"][:] = 1
        np.testing.assert_array_equal(s.initial()["u"], before)
        for f in (s.pool, lambda: s.query(1), lambda: s.handout(first_only=False), s.seal):
            with self.assertRaises(PermissionError):
                f()
        claim = self.bank.systems[s._row["system"]]["rhs"].copy()
        s.lock(claim)
        claim.clear()
        fields = s.pool()
        fields[0] = 0
        self.assertNotEqual(np.linalg.norm(s.pool()[0]), 0.0)
        for invalid in (-1, 32, False, "0", np.float32(0)):
            with self.assertRaises(ValueError):
                s.query(invalid)
        window = s.query(0)
        self.assertEqual(window["u"].shape, (8, 16))
        np.testing.assert_allclose(np.diff(window["x"]), 2 * np.pi / 256)
        self.assertLess(window["x"][0], 0)
        with self.assertRaises(PermissionError):
            s.query(1)
        with self.assertRaises(ValueError):
            s.query(0)
        with self.assertRaises(PermissionError):
            evaluate(s, 0)
        s.lock(None)
        s.seal()
        for f in (lambda: s.query(2), lambda: s.lock(None), s.pool):
            with self.assertRaises(PermissionError):
                f()
        r = evaluate(s, 0)
        self.assertEqual(r["status"], "correct")
        self.assertTrue(r["ambiguous"] and r["overclaim"] and not r["certified_correct"])
        self.assertEqual(r["measured_values"], 25600)
        self.assertEqual(evaluate(s, 1)["measured_values"], 25728)
        self.assertEqual(evaluate(s, 1)["status"], "abstain")
        with self.assertRaises(ValueError):
            evaluate(s, 2)
        self.assertEqual(evaluate(s, 3, stopped_early=True)["purchases"], 1)

    def test_bad_query_does_not_certify(self):
        # The host enumerates margins in this integrity fixture only.
        from physics.evaluation import _evidence

        for pid in self.bank.ids(split="active"):
            probe = self.bank.open_plan(pid)
            margins = [_evidence(probe, (i,))["nearest_pair_sigma"] for i in range(32)]
            for choose, ok in [(np.argmin, False), (np.argmax, True)]:
                s = self.bank.open_plan(pid)
                truth = self.bank.systems[s._row["system"]]["rhs"]
                s.lock(truth)
                s.query(int(choose(margins)))
                s.lock(truth)
                s.seal()
                self.assertFalse(evaluate(s, 0)["certified_correct"])
                self.assertEqual(evaluate(s, 1)["certified_correct"], ok)

    def test_paired_controls_and_active_use_same_draws(self):
        for pid in self.bank.ids(split="active"):
            a = self.bank.open_plan(pid)
            t = a._row
            if t["kind"] == "control":
                continue
            peers = [
                self.bank.open_plan(k)
                for k, r in self.bank.plans.items()
                if r["preparation_id"] == t["preparation_id"]
                and r["noise_percent"] == 1
                and r["split"] == "fixed"
            ]
            self.assertEqual(len(peers), 2)
            for fixed in peers:
                np.testing.assert_array_equal(a.initial()["u"][0], fixed.initial()["u"][0])
                np.testing.assert_allclose(
                    a.initial()["u"] - a._values[2],
                    fixed.initial()["u"] - fixed._values[2],
                    atol=1e-14,
                )
                with self.assertRaises(PermissionError):
                    fixed.query(0)
            extra = self.bank.open(t["task_id"], noise=1, observation_seed=1)
            self.assertFalse(np.array_equal(extra.initial()["u"], a.initial()["u"]))
            np.testing.assert_array_equal(extra.initial()["u"][0], a.initial()["u"][0])

    def test_early_stop_between_checkpoints(self):
        s = self.active()
        for i in range(4):
            s.lock(None)
            s.query(i)
        s.lock("u")
        s.seal()
        r = evaluate(s)
        self.assertEqual((r["purchases"], r["budget"], r["stopped_early"]), (4, 5, True))
        self.assertEqual(evaluate(s, 10, stopped_early=True)["measured_values"], 25600 + 128 * 4)

    def test_races_and_caps(self):
        s = self.bank.open(self.active()._row["task_id"], budget=1)
        s.lock(None)

        def buy(i):
            try:
                s.query(i)
                return 1
            except PermissionError:
                return 0

        with ThreadPoolExecutor(4) as ex:
            self.assertEqual(sum(ex.map(buy, range(4))), 1)
        self.assertEqual(len(s.queries), 1)

    def test_2d_controls(self):
        with self.assertRaises(ValueError):
            self.bank.ids(dimension=2, split="active")
        for pid in self.bank.ids(dimension=2):
            s = self.bank.open_plan(pid)
            packet = s.handout()
            self.assertEqual(set(packet["initial"]), {"x", "y", "t", "u"})
            self.assertEqual(packet["initial"]["u"].shape, (33, 64, 64))
            with self.assertRaises(PermissionError):
                self.bank.open(s._row["task_id"], budget=1)
            s.lock("u_xx")
            s.seal()
            r = evaluate(s)
            self.assertEqual((r["registered_alternatives"], r["measured_values"]), (3, 131072))
            self.assertFalse(r["ambiguous"])

    def test_hidden_boundary(self):
        for dimension in (1, 2):
            for phase in ("development", "heldout"):
                for claim in (None, "invalid !!!", "u"):
                    s = self.bank.open_plan(self.bank.ids(phase=phase, dimension=dimension)[0])
                    s.lock(claim)
                    with self.assertRaises(PermissionError):
                        hidden_initials(s)
                    s.seal()
                    if phase == "development":
                        with self.assertRaises(PermissionError):
                            evaluate(s)
                    if phase == "development" or claim != "u":
                        with self.assertRaises(PermissionError):
                            rollout_errors(s, None)
                        continue
                    for band, size in (
                        ("standard", 5 if dimension == 1 else 3),
                        ("ood", 5 if dimension == 1 else 2),
                    ):
                        truth = s._values[[i for i, r in enumerate(s._mod.ROLES) if r == band]]
                        np.testing.assert_array_equal(truth[:, 0], hidden_initials(s, band))
                        self.assertEqual(rollout_errors(s, truth, band)["median_nmse"], 0.0)
                        self.assertEqual(rollout_errors(s, None, band)["valid"], 0)
                        truth[0, 0] = np.nan
                        self.assertEqual(rollout_errors(s, truth, band)["valid"], size - 1)

    def test_planned_denominators_and_strata(self):
        ids = [
            k
            for k in self.bank.ids()
            if self.bank.plans[k]["law"] == "ac"
            and self.bank.plans[k]["kind"] == "target"
            and self.bank.plans[k]["role"] == "ordinary"
        ]
        rows = {}
        for i, pid in enumerate(ids):
            s = self.bank.open_plan(pid)
            s.lock(None if i else self.bank.systems[s._row["system"]]["rhs"])
            s.seal()
            rows[pid] = evaluate(s)
            summary = summarize(self.bank, ids, rows, checkpoint=0)
            group = summary["by_law"][0]
            self.assertEqual(group["certified_correct_rate"], 0.5)
            self.assertEqual((group["within_5pct_n"], group["within_5pct_mean"]), (1, 1.0))
        for bad in (
            self.bank.ids(noise=5)[0],
            self.bank.ids(phase="development")[0],
            self.bank.ids(dimension=2)[0],
            self.bank.ids(split="active")[0],
            ids[0],
        ):
            with self.assertRaises(ValueError):
                summarize(self.bank, [*ids, bad], rows, checkpoint=0)
        with self.assertRaises(ValueError):
            summarize(self.bank, ids, rows, checkpoint=1)

    @unittest.skipUnless(
        (DEFAULT.parent / "data" / "checksums.json").exists(), "Build the core for bridge"
    )
    def test_transfer_bridge(self):
        with TemporaryDirectory() as d:
            rows = bridge(self.bank, destination=Path(d) / "index")
            for n in CONFIG["primary_noise_percent"]:
                group = [r for r in rows if r["noise_percent"] == n]
                self.assertEqual(Counter(r["phase"] for r in group), {"source": 3, "target": 6})
                self.assertTrue(
                    all(r["budget"] == 0 and r["supervision"] == "unlabelled" for r in group)
                )
                for row in group:
                    if row["bank"] == "physics":
                        item = self.bank.plans[row["plan_id"]]
                        self.assertEqual(item["phase"] == "development", row["phase"] == "source")
                    else:
                        self.assertEqual(row["phase"], "source")
