"""Read one time-first field and score a hand-written equation."""

import numpy as np

from apb.scoring import score
from .make_sample import DIFFUSIVITY, SAMPLE


def main():
    with np.load(SAMPLE, allow_pickle=False) as arrays:
        x, t, u = arrays["x"], arrays["t"], arrays["u"]
    print(f"u[time, space] = {u.shape}, t = {t.shape}, x = {x.shape}")

    # A frozen example submission. In a real trial the host keeps the label private.
    proposal = "u_t = 0.11 * u_xx"
    result = score({"u_xx": DIFFUSIVITY}, proposal, reference=(x, u))
    print(f"Hand-written equation: {proposal}")
    print(f"Signed structure: {result['status']}")
    print(f"Relative coefficient error: {result['coefficient_l2']:.2%}")


if __name__ == "__main__":
    main()
