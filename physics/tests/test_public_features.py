"""Check handout-only features against the registered numerical convention."""

import unittest
import numpy as np
from physics import features, one, two


class PublicFeatures(unittest.TestCase):
    def test_basis(self):
        x = np.r_[one.X, one.X[:8] - 2 * np.pi]
        phi, derivative = features.spatial_basis(x)
        np.testing.assert_allclose(phi, one.g(x), atol=1e-14)
        np.testing.assert_allclose(derivative, one.g_x(x), atol=1e-14)

    def test_velocity_from_noisy_fields(self):
        u = np.random.default_rng(128).normal(size=(3, 64, 64))
        for a, b in zip(features.velocity(u), two.velocity(u), strict=True):
            np.testing.assert_allclose(a, b, atol=1e-13)
        with self.assertRaises(ValueError):
            features.velocity(u[:, :8, :16])
