"""Algebra and data checks only. No selection or discovery algorithm."""

import json
import unittest

import numpy as np

from apb.sequential import generate, validate


class SequentialDataTests(unittest.TestCase):
    def test_certificate(self):
        result = validate()
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["worlds"], 20)
        self.assertEqual(result["trajectories"], 860)
        self.assertEqual(result["fixed_two_max_distinguishable"], 3)
        self.assertEqual(result["feedback_two_leaves"], 4)
        self.assertGreater(result["min_decay_bound"], 0.0)

    def test_only_allowed_modes_are_available(self):
        data = generate(0)
        u = data["u"]
        self.assertEqual(u.shape, (4, 43, 101, 256))
        self.assertEqual(u.dtype, np.float64)
        self.assertEqual(data["x"].shape, (256,))
        self.assertEqual(data["t"].shape, (101,))
        power = np.abs(np.fft.rfft(u[0, :, 0], norm="forward"))
        expected = [1] + [k for k in range(1, 5) for _ in range(8)]
        for row, mode in zip(power[:33], expected, strict=True):
            self.assertEqual(np.flatnonzero(row > 1e-12).tolist(), [mode])
        for row in power[33:]:
            self.assertEqual(np.flatnonzero(row > 1e-12).tolist(), [1, 2, 3, 4, 5])
        self.assertFalse(np.array_equal(u[0, 0, 0], u[0, 0, -1]))

    def test_no_roundoff_side_channel(self):
        data = generate(2)
        u = data["u"]
        self.assertEqual(len({w[0].tobytes() for w in u}), 1)
        for start, signatures in [(1, "AAAA"), (9, "AABB"), (17, "ABBB"), (25, "AAAB")]:
            for index in range(start, start + 8):
                for i, label in enumerate(signatures):
                    for j in range(i):
                        self.assertEqual(
                            u[i, index].tobytes() == u[j, index].tobytes(), label == signatures[j]
                        )

    def test_replay_and_configuration_limits(self):
        first = generate(4)
        replay = generate(np.int64(4))
        np.testing.assert_array_equal(first["u"], replay["u"])
        self.assertEqual(first["coefficients"], replay["coefficients"])
        for p in (-1, 5, 2.0, True):
            with self.assertRaises(ValueError):
                generate(p)


if __name__ == "__main__":
    unittest.main()
