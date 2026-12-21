"""Independent checks for the 1D panel. No reference bank is needed."""

import unittest

import numpy as np

from physics import one


class PreparationTests(unittest.TestCase):
    def test_bands_translations_and_shared_initial_fields(self):
        for law in one.LAWS:
            for p in range(3):
                with self.subTest(law=law, profile=p):
                    u = one.prepare(law, p)
                    self.assertEqual(u.shape, (46, 256))
                    self.assertEqual(one.offset(law, p), 0)
                    np.testing.assert_array_equal(u, one.prepare(law, p, 512)[:, ::2])
                    self.assertEqual(len(np.unique(u, axis=0)), len(u))
                    for j in range(32):
                        np.testing.assert_array_equal(u[4 + j], np.roll(u[4], 8 * j))
                    spectrum = np.abs(np.fft.rfft(u, norm="forward"))
                    for i in (0, 1, *range(36, 46)):
                        expected = np.arange(1, 5) if i < 41 else np.arange(5, 9)
                        np.testing.assert_array_equal(
                            np.flatnonzero(spectrum[i, 1:] > 1e-12) + 1, expected
                        )

    def test_weak_starts_and_informative_windows(self):
        # The public amplitude/spectrum is independent of placement. At 1%
        # noise, only a subset of sensor windows should be decisive.
        for law in one.LAWS:
            with self.subTest(law=law):
                y = one.prepare(law, 0)
                a, b = (one.solve(law, one.spec(law, 0, null), y) for null in (False, True))
                np.testing.assert_array_equal(a[:, 0], y)
                np.testing.assert_array_equal(b[:, 0], y)
                delta = (a - b) / (0.01 * y.std(axis=1)[:, None, None])
                initial = np.linalg.norm(delta[:4, 1:], axis=(1, 2))
                self.assertTrue(np.all(initial[:2] > 2))
                self.assertTrue(np.all(initial[2:] < 2))
                windows = delta[4:36, 50:93:6, :][:, :, np.arange(-8, 8)]
                margin = np.linalg.norm(windows, axis=(1, 2))
                self.assertLess(margin.min(), 1)
                self.assertGreater(margin.max(), 2)

    def test_invalid_data_and_resolution(self):
        a = one.spec("vd", 0)
        field = np.ones((1, 256))
        for bad in (field[0], field[:, :31], field * np.inf, 1j * field):
            with self.assertRaises(ValueError):
                one.solve("vd", a, bad)
        for invalid in (dict(a, D=0), dict(a, b=-1.0), dict(a, b=np.nan), dict(a, D=True)):
            with self.assertRaises(ValueError):
                one.solve("vd", invalid, field)
        with self.assertRaises(ValueError):
            one.prepare("vd", 3)
        with self.assertRaises(ValueError):
            one.solve("vd", a, field, refine=False)


def initial_rate(y):
    """Fourth-order forward time stencil, independent of the solver."""
    return (-25 * y[0] + 48 * y[1] - 36 * y[2] + 16 * y[3] - 3 * y[4]) / (12 * one.T[1])


class EquationTests(unittest.TestCase):
    def test_exact_homogeneous_reactions(self):
        h = 0.35
        for law in ("ac", "adr"):
            params = one.spec(law, 0)
            a = one.solve(law, params, np.full((1, 256), h))[0]
            power = 2 if law == "ac" else 1
            exact = (1 + (h ** (-power) - 1) * np.exp(-power * params["r"] * one.T)) ** (-1 / power)
            np.testing.assert_allclose(a, np.broadcast_to(exact[:, None], a.shape), rtol=0, atol=2e-12)

    def test_drift_direction_and_linear_growth(self):
        x, t = one.X, one.T[:, None]
        for p in range(3):
            a = one.spec("adr", p, True)
            y = one.solve("adr", a, np.cos(2 * x)[None])[0]
            expected = np.exp((a["r"] - 4 * a["D"]) * t) * np.cos(2 * (x - a["c"] * t))
            np.testing.assert_allclose(y, expected, rtol=0, atol=5e-14)

    def test_ch_growth_damping_and_cubic_derivative(self):
        x, t = one.X, one.T[:, None]
        a = one.spec("ch", 0, True)
        u = np.stack([np.sin(x), np.sin(6 * x)])
        y = one.solve("ch", a, u)
        for i, k in enumerate((1, 6)):
            rate = a["kappa"] * k**2 - a["gamma"] * k**4
            np.testing.assert_allclose(y[i], np.exp(t * rate) * u[i], rtol=0, atol=5e-14)
        a = one.spec("ch", 0)
        y = one.solve("ch", a, 0.2 * u[:1])[0]
        cubic_xx = 0.2**3 * (9 * np.sin(3 * x) - 3 * np.sin(x)) / 4
        expected = (a["kappa"] - a["gamma"]) * y[0] + a["kappa"] * cubic_xx
        np.testing.assert_allclose(initial_rate(y), expected, rtol=0, atol=1e-8)
        coefs = one.rhs("ch", 0)
        self.assertEqual(coefs["u*u_x^2"], 2 * coefs["u^2*u_xx"])

    def test_vd_flux_and_broken_translation_symmetry(self):
        a, x = one.spec("vd", 1), one.X
        y = one.solve("vd", a, np.stack([np.sin(2 * x), np.sin(2 * (x - np.pi / 2))]))
        expected = -4 * (a["D"] + a["b"] * one.g(x)) * y[0, 0] + 2 * a["b"] * one.g_x(x) * np.cos(
            2 * x
        )
        np.testing.assert_allclose(initial_rate(y[0]), expected, rtol=0, atol=1e-8)
        np.testing.assert_allclose(y.mean(-1), 0, rtol=0, atol=1e-14)
        self.assertGreater(np.max(np.abs(y[1, -1] - np.roll(y[0, -1], 64))), 1e-5)
        self.assertEqual(one.rhs("vd", 1, True), {"u_xx": a["D"]})


if __name__ == "__main__":
    unittest.main()
