"""Check the public tutorials offline, without a benchmark build."""

import unittest

import numpy as np

from apb.evaluation import evaluate
from apb.numerics import solve
from examples._demo import DemoBank
from examples.make_sample import DIFFUSIVITY, SAMPLE, sample


class TutorialTests(unittest.TestCase):
    def test_public_sample(self):
        with np.load(SAMPLE, allow_pickle=False) as data:
            self.assertEqual(set(data.files), {"x", "t", "u"})
            for name, values in sample().items():
                np.testing.assert_allclose(data[name], values, rtol=1e-12, atol=1e-12)
            self.assertEqual(data["u"].shape, (101, 256))
            simulated = solve(data["x"], data["t"], data["u"][:1], {"u_xx": DIFFUSIVITY})
            np.testing.assert_allclose(simulated[0], data["u"], atol=1e-12)

    def test_demo_budget_and_evidence(self):
        bank = DemoBank()
        host = bank.open(bank.ids("active")[0], budget=1)
        self.assertNotIn("pool", host.handout(first_only=True))
        self.assertTrue(evaluate(host, None)["ambiguous"])
        self.assertEqual(host.pool().shape, (32, 256))
        self.assertEqual(host.query(7)["u"].shape, (8, 16))
        with self.assertRaises(PermissionError):
            host.query(8)

    def test_demo_supervision(self):
        bank = DemoBank()
        for track in ("unlabelled", "source_labelled"):
            for phase in ("source", "validation", "target_ordinary", "target_challenge"):
                key = bank.ids(f"parameter_transfer/{phase}")[0]
                _, label = bank.transfer(
                    "parameter_transfer",
                    phase,
                    key,
                    supervision=track,
                    budget=int(phase == "target_challenge"),
                )
                self.assertEqual(label is not None, track == "source_labelled" and phase == "source")
