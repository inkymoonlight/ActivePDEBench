"""Score hand-written equations on synthetic fields with no dataset build."""

import numpy as np

from expansion.operator_protocol import audit_arm
from expansion.scoring_ext import score


def score_examples():
    """Compare symbolic structure, coefficient constraints and field residuals."""
    x = np.linspace(0.0, 2 * np.pi, 64, endpoint=False)
    wave = np.sin(x)[None, :]
    positive = (x, 1.0 + 0.6 * wave)

    # E01. Expanding the flux gives the same coefficient on both nonlinear terms.
    diffusion = "0.1*u_xx + 0.15*u*u_xx + 0.15*u_x^2"
    flux = score(diffusion, "d_x((0.1 + 0.15*u)*u_x)", reference=positive)
    separate = score(diffusion, "0.1*u_xx + 0.156*u*u_xx + 0.144*u_x^2", reference=positive)

    # E02. Halving the numerator and denominator leaves the reaction unchanged.
    rational = score(
        "0.08*u_xx + 0.36*u/(1 + 0.8*u)",
        "0.08*u_xx + 0.18*u/(0.5 + 0.4*u)",
        reference=positive,
    )

    # E03. Measure the same cubic approximation on two field amplitudes.
    sine = "0.08*u_xx + 0.37*sin(u)"
    cubic = "0.08*u_xx + 0.37*(u - u^3/6)"
    weak = score(sine, cubic, reference=(x, 0.05 * wave))
    strong = score(sine, cubic, reference=(x, 2.5 * wave))
    return flux, separate, rational, weak, strong


def audit_example():
    """Replay a synthetic trace in which the heat equation already suffices."""
    events = [
        {"step": 1, "kind": "propose", "terms": ["sin(u)"], "evidence_id": "demo-1"},
        {"step": 1, "kind": "activate", "terms": ["sin(u)"], "evidence_id": "demo-1"},
        {"step": 2, "kind": "use", "terms": ["u_xx"]},
    ]
    decision = score("0.12*u_xx", "0.12*u_xx")
    return audit_arm(
        "Ours-Full",
        events,
        final_terms=decision["coefficients"],
        status=decision["status"],
        is_null=True,
        strict=False,
    )


def main():
    flux, separate, rational, weak, strong = score_examples()
    print(f"E01  Flux form: {flux['status']}, shared-coefficient gap {flux['relation_error']:.2%}")
    print(
        f"     Separate terms: {separate['status']}, gap {separate['relation_error']:.2%} "
        f"(within 5%: {separate['relation_within_5pct']})"
    )
    print(f"E02  Rescaled fraction: {rational['status']}, normalized k = {rational['denominator_k']}")
    print(f"E03  Cubic approximation: {weak['status']} structure")
    print(
        f"     Relative RHS error at amplitudes 0.05 and 2.5: "
        f"{weak['reference_relative_l2']:.3g} and {strong['reference_relative_l2']:.3g}"
    )
    audit = audit_example()
    print(
        f"Heat control: added an operator = {audit['null_activation']}, "
        f"accepted a false law = {audit['null_false_accept']}"
    )


if __name__ == "__main__":
    main()
