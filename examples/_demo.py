"""Small public data source for exercising the same host API as a full build."""

import numpy as np

from apb.build import split
from apb.dataset import Bank
from apb.design import STRIDE, T, X
from apb.numerics import solve
from .make_sample import DIFFUSIVITY, SEED


class DemoBank(Bank):
    """Provide in-memory trajectories for a single illustrative parameter split."""

    def __init__(self):
        self.tasks = {}
        self.systems = {}
        # The split reserves profiles 1–3 for sources, 4 for validation, 5 for tests.
        for profile, diffusivity in [(1, 0.071), (4, 0.092), (5, DIFFUSIVITY)]:
            for term, sign in [("u_xx", 1), ("u_xxxx", -1)]:
                name = f"demo-{term}-{profile}"
                item = dict(system=name, family="F1", group="demo", profile=profile, code="demo")
                self.systems[name] = dict(**item, coefficients={term: sign * diffusivity})
                for start in (0, 4):
                    self.tasks[f"{name}-{start}"] = dict(**item, start=start)
        self.splits = split(self.tasks)

    def reference(self, system, *, shifted=False):
        if shifted:
            raise ValueError("Use a full build for the shifted test set")
        item = self.systems[system]
        rng = np.random.default_rng([SEED, item["profile"]])
        phase = rng.uniform(0, 2 * np.pi, size=(19, 1))

        # Each pair sees the same preparations. A single k=1 mode decays identically
        # under both laws. Adding higher frequencies gives the probe a new signal.
        fields = np.sin(X + phase)
        fields[:4] += 0.3 * np.sin(3 * X - phase[:4])
        fields[8] += 0.05 * np.exp(12 * (np.cos(X - phase[8]) - 1))
        fields[9:] += 0.2 * np.sin(2 * X - phase[9:])
        solutions = solve(X, T, fields, item["coefficients"])
        rate = abs(next(iter(item["coefficients"].values())))
        solutions[4:8] = fields[4:8, None, :] * np.exp(-rate * T)[None, :, None]
        probes = np.stack([np.roll(solutions[8], i * STRIDE, axis=1) for i in range(32)])
        return np.concatenate([solutions[:8], probes, solutions[9:]])
