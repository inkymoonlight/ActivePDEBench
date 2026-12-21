"""Analytic, invariant and grid-refinement checks for individual PDE laws."""

import unittest

import numpy as np

from expansion.numerics_ext import solve


def grid(n):
    return np.arange(n) * 2 * np.pi / n


X = grid(256)
T = np.linspace(0.0, 1.0, 101)
P = {"D": 0.09, "b": 0.055, "r": 0.43, "k": 1.22}


class SolverTests(unittest.TestCase):
    def test_exact_linear_modes(self):
        initial = 0.3 + 0.04 * np.sin(3 * X)
        decay = 0.3 + 0.04 * np.exp(-9 * P["D"] * T[:, None]) * np.sin(3 * X)
        for law, rate in (("heat", 0.0), ("linear", P["r"])):
            expected = decay * np.exp(rate * T[:, None])
            actual = solve(X, T, initial[None], law, P)
            self.assertEqual(actual.shape, (1, 101, 256))
            self.assertEqual(actual.dtype, np.float64)
            np.testing.assert_array_equal(actual[0, 0], initial)
            np.testing.assert_allclose(actual[0], expected, rtol=0, atol=1e-14)

    def test_conservative_diffusion_law(self):
        # The squared-gradient and u*u_xx terms each supply half of the second harmonic.
        initial = 0.25 + 0.2 * np.cos(3 * X)
        t = np.arange(3) * 2e-5
        y = solve(X, t, initial[None], "E01", P)[0]
        velocity = (-3 * y[0] + 4 * y[1] - y[2]) / (2 * t[1])
        expected = -(P["D"] + 0.25 * P["b"]) * 9 * 0.2 * np.cos(3 * X) - 9 * 0.04 * P["b"] * np.cos(
            6 * X
        )
        np.testing.assert_allclose(velocity, expected, rtol=0, atol=2e-9)
        solution = solve(X, T, initial[None], "E01", P)[0]
        np.testing.assert_allclose(solution.mean(axis=1), initial.mean(), rtol=0, atol=2e-13)
        self.assertGreaterEqual(solution.min(), initial.min() - 1e-12)
        self.assertLessEqual(solution.max(), initial.max() + 1e-12)

    def test_weak_perturbation_is_resolved(self):
        # Distinguish O(epsilon^2) physics from a spurious linear mismatch.
        center = 0.28
        amplitude = np.array([0.0001, 0.00005])
        initial = center + amplitude[:, None] * np.sin(2 * X)
        exact_linearization = {"D": P["D"] + P["b"] * center}
        a = solve(X, T, initial, "E01", P)
        b = solve(X, T, initial, "heat", exact_linearization)
        difference = np.linalg.norm(a - b, axis=(1, 2))
        self.assertGreater(difference[1], 1e-10)
        self.assertAlmostEqual(difference[0] / difference[1], 4.0, places=4)

    def test_uniform_reactions(self):
        # For spatial constants all derivatives vanish. The separated-variable
        # integral for E02 avoids requiring a Lambert W implementation.
        c = np.array([1.0e-6, 0.1, 1.0, 2.0, 4.8])[:, None]
        initial = c * np.ones_like(X)
        rate_time = P["r"] * T
        u = solve(X, T, initial, "E02", P)[:, :, 0]
        residual = np.log(u / c) + P["k"] * (u - c) - rate_time
        np.testing.assert_allclose(residual, 0.0, atol=1.0e-11)
        expected = c * np.exp(rate_time) / (1 + P["k"] * c * np.expm1(rate_time))
        np.testing.assert_allclose(
            solve(X, T, initial, "fisher", P)[:, :, 0], expected, rtol=1.0e-9, atol=1.0e-14
        )

        c = np.array([-3.8, -2.8, 0.01, 1.0, 3.0, 3.6])[:, None]
        expected = 2 * np.arctan(np.exp(rate_time) * np.tan(c / 2)) + 2 * np.pi * np.round(
            c / (2 * np.pi)
        )
        u = solve(X, T, c * np.ones_like(X), "E03", P)
        np.testing.assert_allclose(u[:, :, 0], expected, rtol=0, atol=1.0e-11)

    def test_refinement_and_batch_consistency(self):
        for law, peak in [("E01", 1.65), ("E02", 7.0), ("E03", 3.8), ("fisher", 7.0)]:

            def initial(x):
                pulse = 1.0e-5 + (peak - 1.0e-5) * np.exp(12 * (np.cos(x - 0.7) - 1))
                return np.stack([pulse, 1.0e-6 * (1 + 0.35 * np.sin(2 * x))])

            with self.subTest(law=law):
                coarse = solve(X, T, initial(X), law, P)
                fine = solve(grid(512), T, initial(grid(512)), law, P, refine=2)[:, :, ::2]
                relative = np.linalg.norm(fine - coarse, axis=(1, 2)) / np.linalg.norm(
                    fine, axis=(1, 2)
                )
                self.assertLess(relative.max(), 1.0e-6)
                if law in ("E01", "E02", "fisher"):
                    self.assertGreater(coarse.min(), 0.0)
                np.testing.assert_allclose(
                    coarse[1:], solve(X, T, initial(X)[1:], law, P), rtol=1.0e-13, atol=1.0e-15
                )

    def test_reject_invalid_inputs(self):
        valid = np.ones((1, len(X)))
        for law, p, u in [
            ("E01", {"D": 0.1, "b": 1}, -valid),
            ("E02", P, -valid),
            ("heat", {"D": -1}, valid),
            ("other", P, valid),
            ("fisher", {"D": 0.1, "r": 1}, valid),
            ("linear", {**P, "r": np.nan}, valid),
            ("heat", P, valid + np.nan),
            ("heat", P, valid + 1j),
            ("heat", P, valid[0]),
        ]:
            with self.assertRaises(ValueError):
                solve(X, T, u, law, p)
        for x, t, refine in [(X, T, 0), (X, T, 1.5), (X, T[1:], 1), (X**2, T, 1), (X, T**2, 1)]:
            with self.assertRaises(ValueError):
                solve(x, t, valid, "E03", P, refine=refine)


if __name__ == "__main__":
    unittest.main()
