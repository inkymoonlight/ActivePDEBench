import unittest

import numpy as np

from apb.controls import NAMES, plan, project_to_sensors


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(256) * 2 * np.pi / 256
        self.sensors = {"x": self.x, "sensor_x": self.x[[0, 1, 255]]}

    def test_permutations_and_replay(self):
        pool = np.random.default_rng(0).normal(size=(32, 256))
        pool.flags.writeable = False
        for name in NAMES:
            with self.subTest(name=name):
                order = plan(name, pool, 2026, **self.sensors)
                self.assertEqual(sorted(order), list(range(32)))
                self.assertTrue(all(type(i) is int for i in order))
                self.assertEqual(order, plan(name, pool, 2026, **self.sensors))

    def test_all_ties_follow_seed_even_for_duplicate_rows(self):
        pool = np.ones((32, 256))
        priority = plan("uniform_random", pool, 18)
        self.assertNotEqual(priority, plan("uniform_random", pool, 19))
        for name in NAMES:
            self.assertEqual(plan(name, pool, 18, **self.sensors), priority)

    def test_spectrum_ties_under_phase_and_offset(self):
        pool = np.array([np.sin(self.x + i / 9) + (i % 3) for i in range(32)])
        for name in ("max_std", "broadband", "spectral_outlier"):
            self.assertEqual(plan(name, pool, 5), plan("uniform_random", pool, 5))

    def test_energy_spectrum_and_outlier(self):
        base = np.sin(self.x)
        pool = np.tile(base, (32, 1))
        pool[2] = 2 * base
        pool[3] = 1.1 * (base + np.sin(5 * self.x))
        self.assertEqual(plan("max_std", pool, 8)[0], 2)
        self.assertEqual(plan("broadband", pool, 8)[0], 3)
        self.assertEqual(plan("spectral_outlier", pool, 8)[0], 3)

    def test_window_energy_and_maximin(self):
        pool = np.zeros((32, 256))
        pool[5, 0] = 1
        pool[7, 128] = 2
        self.assertEqual(plan("sensor_energy", pool, 1, **self.sensors)[0], 5)
        self.assertEqual(plan("space_filling", pool, 1)[:2], [7, 5])

    def test_unwrapped_window_keeps_sensor_order(self):
        field = np.arange(3 * 5 * 256).reshape(3, 5, 256)
        indices = np.r_[248:256, 0:8]
        window = np.arange(-8, 8) * self.x[1]
        for shift in (-2 * np.pi, 0, 2 * np.pi):
            projected = project_to_sensors(field, self.x, window + shift)
            np.testing.assert_array_equal(projected, field[..., indices], strict=True)
        self.assertEqual(project_to_sensors(field[0, 0], self.x, window).shape, (16,))

    def test_window_energy_uses_wrapped_coordinates(self):
        pool = np.zeros((32, 256))
        pool[7, 248] = 3
        pool[9, 7] = 2
        pool[3, 247] = 4
        window = np.arange(-8, 8) * self.x[1]
        order = plan("sensor_energy", pool, 31, x=self.x, sensor_x=window)
        self.assertEqual(order[:2], [7, 9])
        self.assertEqual(order, plan("sensor_energy", pool, 31, x=self.x, sensor_x=window + 2 * np.pi))

    def test_projection_rejects_duplicates_and_non_grid_sensors(self):
        for sensors in ([0, 2 * np.pi], [-self.x[1], self.x[-1]], [2 * np.pi + self.x[1] / 2]):
            with self.assertRaises(ValueError):
                project_to_sensors(self.x, self.x, sensors)
        with self.assertRaises(ValueError):
            project_to_sensors(np.ones((256, 16)), self.x, self.x[:16])

    def test_other_grids_preserve_exact_subset_behavior(self):
        grid = np.arange(256, dtype=float) / 8
        subset = grid[[255, 3, 98]]
        np.testing.assert_array_equal(project_to_sensors(grid, grid, subset), subset)
        with self.assertRaises(ValueError):
            project_to_sensors(grid, grid, [-grid[1]])

    def test_bad_inputs(self):
        pool = np.zeros((32, 256))
        for bad in (pool[:31], pool[:, :255], pool.astype(complex), pool + np.nan):
            with self.assertRaises(ValueError):
                plan("max_std", bad, 0)
        for bad in (None, [], [self.x[1], self.x[1]], [1e6], [self.x[1] / 2]):
            with self.assertRaises(ValueError):
                plan("sensor_energy", pool, 0, x=self.x, sensor_x=bad)
        with self.assertRaises(ValueError):
            plan("adaptive", pool, 0)
        with self.assertRaises(ValueError):
            plan("max_std", pool, None)


if __name__ == "__main__":
    unittest.main()
