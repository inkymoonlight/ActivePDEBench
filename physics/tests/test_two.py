"""Checks independent of the generated 2D bank."""

import unittest

import numpy as np

from physics import two
from physics.etd import weights


class PreparationTests(unittest.TestCase):
    def test_shared_preparations_and_shift(self):
        n = len(two.X)
        self.assertEqual(
            two.ROLES, ("ordinary", "ordinary", "standard", "standard", "standard", "ood", "ood")
        )
        self.assertEqual((n, len(two.Y), len(two.T)), (64, 64, 33))
        modes = n * np.fft.fftfreq(n)
        band = np.maximum(abs(modes), abs(modes[:, None]))
        starts = set()
        for p in range(3):
            u = two.prepare("ns2d", p)
            self.assertEqual(u.shape, (7, n, n))
            np.testing.assert_allclose(u.mean(axis=(1, 2)), 0, atol=1e-13)
            for field, role in zip(u, two.ROLES, strict=True):
                starts.add(field.tobytes())
                active = set(band[np.abs(np.fft.fft2(field)) > 1e-9])
                self.assertEqual(active, {4, 5} if role == "ood" else {1, 2, 3})
            for law in two.LAWS:
                np.testing.assert_array_equal(u, two.prepare(law, p))
                fine = two.prepare(law, p, 2 * n)
                np.testing.assert_allclose(u, fine[:, ::2, ::2], rtol=0, atol=1e-13)
        self.assertEqual(len(starts), 21)

    def test_parameters_and_truth(self):
        for law in two.LAWS:
            for p in range(3):
                c = two.spec(law, p)
                terms = two.rhs(law, p)
                self.assertEqual(terms["u_xx"], c["D"])
                self.assertEqual(terms["u_yy"], c["D"])
                c["D"] = 0
                self.assertGreater(two.spec(law, p)["D"], 0)
        self.assertEqual(two.rhs("ns2d", 1)["vx*u_x"], -1)
        self.assertEqual(two.rhs("ns2d", 1)["vy*u_y"], -1)
        a = two.spec("adr2d", 0)
        self.assertEqual(two.rhs("adr2d", 0)["u^2"], -a["r"] * a["k"])
        self.assertEqual(two.rhs("ac2d", 0)["u^3"], -two.spec("ac2d", 0)["r"])
        self.assertEqual(two.rhs("burgers2d", 2)["u*u_y"], -two.spec("burgers2d", 2)["cy"])

    def test_reject_modified_data(self):
        bad = np.zeros((7, len(two.T), len(two.Y), len(two.X)))
        with self.assertRaises(ValueError):
            two.check("ns2d", 1, bad)
        bad[:, 0] = two.prepare("ns2d", 1)
        bad[1, 4, 0, 0] = 1
        with self.assertRaises(ArithmeticError):
            two.check("ns2d", 1, bad)


class SolverTests(unittest.TestCase):
    def test_etdrk4_zero_limits_and_complex_symmetry(self):
        z = np.array([[0, 1e-15], [-3j, 3j]])
        dt = 0.03125
        coeffs = weights(z, dt)
        for a, expected in zip(coeffs, (1, 1, dt / 2, dt / 6, dt / 6, dt / 6), strict=True):
            self.assertEqual(a.shape, z.shape)
            np.testing.assert_allclose(a[0], expected, atol=1e-15, rtol=0)
            np.testing.assert_allclose(a[1, 0], a[1, 1].conjugate(), atol=1e-15, rtol=0)
        with self.assertRaises(ValueError):
            weights(z, 0)

    def test_uniform_reaction_solutions(self):
        t = two.T
        y = 0.35
        initial = np.full((1, 16, 16), y)
        for law in ("ac2d", "adr2d"):
            c = two.spec(law, 0)
            values = two.solve(law, c, initial)
            if law == "ac2d":
                exact = y / np.sqrt(y**2 + (1 - y**2) * np.exp(-2 * c["r"] * t))
            else:
                exact = y * np.exp(c["r"] * t) / (1 + c["k"] * y * np.expm1(c["r"] * t))
            self.assertLess(np.max(abs(values[0] - exact[:, None, None])), 1e-9)

    def test_advected_oblique_wave(self):
        c = {**two.spec("adr2d", 1), "r": 0}
        x, y, t = two.X[::4], two.Y[::4, None], two.T[:, None, None]
        phase = x - 2 * y - (c["cx"] - 2 * c["cy"]) * t
        exact = np.exp(-5 * c["D"] * t) * np.sin(phase)
        np.testing.assert_allclose(two.solve("adr2d", c, exact[:1])[0], exact, atol=1e-12, rtol=0)

    def test_burgers_cole_hopf(self):
        # For a single oblique direction the scalar equation reduces to 1D.
        c = {"cx": 0.85, "cy": 0.40, "D": 0.08}
        speed = 2 * c["cx"] + c["cy"]
        mean = 0.075
        t = two.T[:, None, None]
        phase = 2 * two.X + two.Y[:, None] - mean * speed * t
        amp = 0.12 * np.exp(-5 * c["D"] * t)
        exact = mean + 10 * c["D"] * amp * np.sin(phase) / (speed * (1 + amp * np.cos(phase)))
        values = two.solve("burgers2d", c, exact[:1])[0]
        np.testing.assert_allclose(values, exact, atol=1e-9, rtol=0)

    def test_velocity_and_nonlinear_transport_sign(self):
        # Different Laplacian eigenvalues ensure nonzero advective transport.
        x, y = np.meshgrid(two.X[::2], two.Y[::2])
        w = np.sin(x) + 0.6 * np.cos(2 * y)
        vx, vy = two.velocity(w[None, None])
        np.testing.assert_allclose(vx[0, 0], -0.3 * np.sin(2 * y), atol=1e-12)
        np.testing.assert_allclose(vy[0, 0], -np.cos(x), atol=1e-12)
        c = two.spec("ns2d", 0)
        values = two.solve("ns2d", c, w[None])[0]
        derivative = np.einsum("t,tyx->yx", [-25, 48, -36, 16, -3], values[:5]) / (12 * two.T[1])
        rhs = -0.9 * np.sin(2 * y) * np.cos(x) - c["D"] * (np.sin(x) + 2.4 * np.cos(2 * y))
        np.testing.assert_allclose(derivative, rhs, atol=2e-5, rtol=0)

    def test_reject_invalid_inputs(self):
        for p in (-1, 3, 0.0, True):
            with self.assertRaises(ValueError):
                two.spec("ac2d", p)
        with self.assertRaises(ValueError):
            two.prepare("unknown", 1)
        for n in (9, 17, 0, 16.5):
            with self.assertRaises(ValueError):
                two.prepare("ac2d", 1, n=n)
        c = two.spec("ns2d", 1)
        u = np.zeros((1, 16, 16))
        for field in (u[0], u + 1, u + 0j, u + np.nan, u[:, :12], u[:0]):
            with self.assertRaises(ValueError):
                two.solve("ns2d", c, field)
        for params in ({"D": 0}, {"D": True}, {"D": 0.02, "extra": 0.01}, {"D": np.inf}):
            with self.assertRaises(ValueError):
                two.solve("ns2d", params, u)
        with self.assertRaises(ValueError):
            two.solve("ns2d", c, u, refine=0)


if __name__ == "__main__":
    unittest.main()
