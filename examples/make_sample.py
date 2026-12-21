"""Regenerate the public heat example with a seed reserved for this tutorial."""

from pathlib import Path

import numpy as np

from apb.design import T, X

SAMPLE = Path(__file__).resolve().parents[1] / "sample_data" / "heat.npz"
SEED = 813142
DIFFUSIVITY = 0.12


def sample():
    phase_1, phase_3 = np.random.default_rng(SEED).uniform(0, 2 * np.pi, size=2)
    first = 0.75 * np.sin(X + phase_1) * np.exp(-DIFFUSIVITY * T[:, None])
    third = 0.25 * np.sin(3 * X + phase_3) * np.exp(-9 * DIFFUSIVITY * T[:, None])
    return {"x": X, "t": T, "u": first + third}


if __name__ == "__main__":
    np.savez_compressed(SAMPLE, **sample())
    print(f"Wrote {SAMPLE.name} with seed {SEED}")
