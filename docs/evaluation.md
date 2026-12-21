# Core evaluation protocol

[Overview](../README.md) · [Task design](design.md) · [Generalization](generalization.md)

Two questions determine the primary scores. Did the submitted equation recover the correct terms and signs? Could the observations available at submission distinguish the true equation from its registered alternatives?

For E01–E03 use the [expansion scorer and operator audit](expansion.md#scoring-and-operator-permissions). It supports variable denominators and trigonometric functions. Keep its control statistics separate from the core family scores.

For configurations 13–20 use the [physics host](physics.md). Its sessions lock a submission at each checkpoint and require sealing before scoring. It separates the new control groups, dimensions and prediction bands.

## What counts as a measurement

At full density the initial trajectory has 101 frames on 256 spatial points. The prescribed initial field is known, leaving **25,600 measured values**. Record the budget cap, actual purchases and measured values separately.

| Protocol | Additional purchases | New readings per purchase |
|---|---|---:|
| Fixed observation | 0 | 0 |
| Active placement, `window` | 0, 1, 2, 3, 5, 10 | 8 times × 16 sensors = 128 |
| Full observation control, `full` | Same checkpoints | 100 times × 256 points = 25,600 |
| [Sequential feedback](feedback.md) | 0, 1, 2 | 25,600 |

For active placement, freeze the zero-budget submission before revealing the 32 preparations and the sensor window. Each purchase opens one previously unused preparation. A window may cross the periodic seam. Integrate the candidate on the entire domain from the selected initial field, then compare predicted and measured values at the returned coordinates with [`forward_residual`](../apb/observation.py). The local window has no periodic boundary of its own.

## Score a decision

After `python -m apb build data`, run this host-side interface check from the repository root. It uses a fixed action and an explicit abstention.

```python
from apb.dataset import Bank
from apb.evaluation import evaluate

bank = Bank()
session = bank.open(bank.ids("active")[0], budget=1, noise=1)
initial_packet = session.handout(first_only=True)
assert "pool" not in initial_packet
window = session.query(0)
assert window["u"].shape == (8, 16)
record = evaluate(session, None)
assert record["status"] == "abstain"
assert record["measured_values"] == 25_728
```

In a study, lock each prediction and action history before grading. Replay the corresponding prefix in the trusted host for each checkpoint. Keep scores and reference fields private throughout selection.

The [scorer](../apb/scoring.py) expands derivatives, combines polynomial terms and keeps coefficients of absolute magnitude at least $10^{-10}$ in benchmark coordinates. A valid equation with exactly the reference terms and signs earns a raw hit. For example, `-d_x(u^2)/2` and `-u*u_x` give the same term.

The [evidence check](../apb/evaluation.py) compares **clean reference predictions at observed positions**. For each rival, let $d_j$ be the vector of differences in acquisition $j$, including the initial trajectory but excluding its known first frame. Let $s_j$ be the spatial standard deviation of the full prepared field.

| Setting | Separation from one rival | Unresolved when |
|---|---|---|
| Independent Gaussian noise, fraction $r>0$ | $\sqrt{\sum_j \lVert d_j\rVert_2^2/(r s_j)^2}$ | Below 2 |
| Clean | $\max_j \left(\mathrm{RMS}(d_j)/s_j\right)$ | Below $10^{-6}$ |

Any unresolved rival makes the decision ambiguous. These [thresholds](../apb/config.json) concern a finite set of alternatives. They give no guarantee of global identifiability. KS has no registered rival and uses the structural test alone. Report KS separately as a stress case.

| Primary metric | Numerator over planned trials |
|---|---|
| `certified_correct_rate` | Raw hits with no unresolved rival |
| `false_or_overclaim_rate` | Incorrect equations or unique equations submitted under ambiguity, counting overlaps once |

A lucky guess under ambiguity earns a raw hit and an overclaim. Report coverage and separate counts for abstentions (`None`), invalid expressions, technical failures (`failed=True`) and unrun trials. All stay in the planned denominator. Conditional risk uses only valid equation submissions.

## Diagnostics and aggregation

- For predicted and reference term sets $P,T$, unsigned F1 is $2\lvert P\cap T\rvert/(\lvert P\rvert+\lvert T\rvert)$. For equal term sets, report relative coefficient L2 error, maximum termwise relative error and the fraction within 5% on every term. Include the number of eligible submissions.
- Contribution checks at $10^{-6}$ and $10^{-4}$ normalize each term's absolute coefficient times its RMS on ten clean hidden initial fields by the largest contribution in that expression.
- Use [`summarize`](../apb/scoring.py) on one method, protocol, noise level and checkpoint at a time. `family_macro` averages within each physical instance, across instances within each family, then across families equally. `overall` weights trials equally. Supply `planned_by_system` and `planned_ambiguous` for missing rows. Keep sequential scores separate.
- Compare acquisition policies with matched starts, budgets, refitting opportunities and seeds. Include the [six static controls](../apb/controls.py) and a precommitted version of the adaptive policy. Track solver calls, model calls, tokens, runtime, retries and fees. Separate development costs from target costs.
