# Generalization and transfer

[Overview](../README.md) · [Equations](equations.md) · [Evaluation](evaluation.md)

**Rediscovery** asks whether a method can infer an equation from a new observation. **Frozen prediction** asks whether a previously submitted equation can reproduce new trajectories with its coefficients fixed. Report these outcomes separately.

## Which core profiles can a method see?

The following splits apply to the core. The [operator expansion](expansion.md) has its own profiles. Only its P1 is for development. Its P2 and P3 are held out.

The [additional physics profiles](physics.md#transfer) also reserve P1 for development. Their frequency-shift holdouts and cross-dimensional transfer index are separate from the core folds.

Each of the nine equations has ten [parameter profiles](../apb/config.json). The benchmark assigns roles using the actual coefficients of the equations in benchmark coordinates.

| Profiles | Instances | Role |
|---|---:|---|
| P1–P3 | 27 | Source for development |
| P4 | 9 | Validation and checkpoint selection |
| I1–I3 | 27 | Held-out in-distribution (ID) instances. Each coefficient falls inside its P1–P3 range |
| P5–P7 | 27 | Out-of-distribution (OOD) instances. At least one coefficient lies outside its P1–P4 range |

ID here means interpolation within specified ranges. The core P1–P5 comparison overlaps development and the parameter test. Freeze the method before inspecting those results. If P5 informed a design decision, report that exposure and reserve I2/P6 and I3/P7 for independent confirmation.

## Four comparisons

| Shift | Paired comparison | Interpretation |
|---|---|---|
| Parameters | I1 vs P5, I2 vs P6, I3 vs P7 | Ordinary starts share the same initial array. Challenge preparations also depend on the mechanism, so challenge results measure a combined change. |
| Initial conditions | Ordinary vs shifted starts at the same I profile | The shifted fields have nonzero spatial modes 1, 2, 5 and 6 after mean removal. This combination is absent from development. |
| Noise | 1% vs 5% or 10% on the same I tasks | Reuse the normalized perturbation. If higher noise informed development, describe the comparison as robustness to noise. |
| Family history | Include or exclude same-family development tasks, then test on identical I targets | Match supervision, model, history size, compute and update opportunities, or disclose differences. |

![A standard field has modes 1 through 4. The shifted field has modes 1, 2, 5 and 6.](../figures/initial_conditions.png)

In this illustration the two fields use the same random draw for amplitudes and phases before peak normalization. The upper row illustrates an ordinary four-mode preparation. KS uses seven modes for its ordinary starts. The shifted band is common to all nine equations.

For initial-condition rediscovery, run the two searches independently. The optional `ic_active` comparison keeps the original acquisition pool, sensor locations and budget. The shift applies to the starting observation. The subsequent queries may sample familiar conditions.

For frozen prediction, lock the equation, coefficients, solver and tolerances on each ordinary I task. For both `standard` and `ood_ic`, obtain ten initial fields from `hidden_initials(session, distribution)`. Propagate each field separately. Submit arrays of shape `(10, 101, 256)` to [`rollout_errors`](../apb/evaluation.py). The shifted discovery input is separate from these ten test fields. The 27 primary instances provide 270 paired holdout positions.

Exclude the prescribed first frame from the error calculation. For one trajectory, the metric is

$$
\operatorname{NMSE}=\frac{\sum_{t>0,x}(\hat u_{t,x}-u_{t,x})^2}
{\sum_{t>0,x}u_{t,x}^2+10^{-10}}.
$$

Report the median over valid integrations and the valid count out of ten. Nonfinite predictions and mismatched initial frames count as failed integrations. Define a positive deterioration gap as ID minus OOD for recovery rates and OOD minus ID for errors.

## Transfer permissions

| Supervision | Source | Validation | Target |
|---|---|---|---|
| `unlabelled` | Permitted observations and self-computed diagnostics | Observation-based selection | Frozen checkpoint |
| `source_labelled` | Also receives source coefficients and structure | Observation-based selection | Frozen checkpoint |

Both tracks reserve official scoring and hidden rollouts for evaluation. Development uses 0% and 1% noise only. Reset all state between folds. Restore the same frozen checkpoint before each target and prevent feedback from carrying into the next target. Compare with a cold start on each identical target. Labelled and unlabelled outcomes belong in separate tables.

The [split builder](../apb/build.py) removes each held-out family and its paired rivals from development. In particular, withholding F2 removes the F4 KdV partner of advection. Counts below are task starts before noise repetitions. Each target count applies **separately** to fixed ordinary and active challenge targets.

| Held out | Source | Validation | `family_transfer` targets per type | `family_ood` targets per type |
|---|---:|---:|---:|---:|
| F1 | 42 | 14 | 10 | 6 |
| F2 | 30 | 10 | 15 | 9 |
| F3 | 42 | 14 | 10 | 6 |
| F4 | 36 | 12 | 10 | 6 |

## Inspect a fold

After `python -m apb build data`, run this in the trusted host.

```python
from apb.dataset import Bank

bank = Bank()
fold = "family_ood/F2"
for phase in ("source", "validation", "target_ordinary", "target_challenge"):
    print(phase, len(bank.ids(f"{fold}/{phase}")))

key = bank.ids(f"{fold}/target_challenge")[0]
session, label = bank.transfer(
    fold, "target_challenge", key, supervision="unlabelled", budget=2
)
assert label is None
packet = session.handout(first_only=True)
assert "pool" not in packet
```

The generated `data/plans.csv` contains overlapping views. Filter by tier, subset, split, phase and noise before pairing on `matched_item_id`. Preserve `cluster_id` for uncertainty estimates. Changing the noise or algorithm seed creates a repeat of the same physical instance. Keep all identifiers, labels, seeds, files and session objects inside the host. Give the method isolated copies of permitted observations and temporary aliases.
