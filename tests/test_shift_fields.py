"""Qualification of held-out ICs. No discovery algorithm is run."""

import unittest

import numpy as np

from apb.design import CFG, PROFILES, T, X, equations, prepare
from apb.shift_fields import prepare_shift, solve_shift, validate_shift


class ShiftFieldTests(unittest.TestCase):
    def test_contiguous_gap_is_disjoint_from_all_core_shapes(self):
        # Rotations, amplitude scalings and DC shifts preserve harmonic support.
        def support(field):
            magnitude = np.abs(np.fft.rfft(field))[1:]
            return tuple(np.flatnonzero(magnitude > 1e-10 * magnitude.max()) + 1)

        seen = set()
        for group in CFG["groups"]:
            for p, profile in enumerate(PROFILES):
                fields = prepare_shift(group, profile)
                self.assertEqual(fields.shape, (11, 256))
                np.testing.assert_array_equal(fields, prepare_shift(group, profile))
                for field in fields:
                    self.assertEqual(support(field), (1, 2, 5, 6))
                    self.assertNotIn(field.tobytes(), seen)
                    seen.add(field.tobytes())
                for original in prepare(group, p):
                    self.assertNotEqual(support(original), (1, 2, 5, 6))

    def test_analytic_heat_trajectory_and_qualification(self):
        group, eq = "decay", "heat"
        coeffs = equations(group, 0)[eq]
        initial = prepare_shift(group, "P1")
        fields = solve_shift(eq, initial, coeffs)
        k = np.arange(len(X) // 2 + 1)
        expected = np.fft.irfft(np.fft.rfft(initial) * np.exp(-(k**2) * coeffs["u_xx"] * T[-1]))
        np.testing.assert_allclose(fields[:, -1], expected, rtol=0, atol=2e-13)
        record = validate_shift(group, "P1", eq, coeffs, fields)
        self.assertEqual(record["checked"], 11)
        self.assertLess(record["max_rel_l2"], 1e-5)
        with self.assertRaises(ValueError):
            validate_shift(group, "P1", eq, equations(group, 1)[eq], fields)
        fields[0, -1, 0] += 0.01
        fields[0, -1, 1] -= 0.01
        with self.assertRaises(ArithmeticError):
            validate_shift(group, "P1", eq, coeffs, fields)

    def test_pair_shares_initials_and_preserves_concentration(self):
        initial = prepare_shift("growth", "I1")
        for eq, coeffs in equations("growth", PROFILES.index("I1")).items():
            fields = solve_shift(eq, initial, coeffs)
            np.testing.assert_array_equal(fields[:, 0], initial)
            self.assertGreater(fields.min(), 0.0)
            if eq == "fisher":
                self.assertLessEqual(fields.max(), 1.0)

    def test_rejects_unknown_group_or_profile(self):
        with self.assertRaises(ValueError):
            prepare_shift("sequential", "P1")
        with self.assertRaises(ValueError):
            prepare_shift("wave", "P10")


if __name__ == "__main__":
    unittest.main()
