# ActivePDEBench

[中文说明](README_CN.md) · [Quick start](#quick-start) · [Core PDEs](docs/equations.md) · [Operator expansion](#operator-expansion) · [Scoring](docs/evaluation.md) · [Reproducibility](docs/reproduction.md)

**When two PDEs explain the same observation, which experiment would tell them apart?**

ActivePDEBench is a synthetic benchmark for discovering one-dimensional, scalar partial differential equations from observations. **Nine core PDEs** test evidence, experiment selection and transfer. **Three additional mechanisms** test when a method should expand its library of mathematical terms.

![Space–time fields for the nine PDEs. The horizontal axis is space and time increases upward.](figures/equations.png)

*Each panel shows the first ordinary trajectory of profile P1, with its own color range. All nine equations use the same periodic grid of 256 positions and 101 time points.*

## What the benchmark measures

| Task | Input and decision | Core evaluation |
|---|---|---:|
| Fixed observation | Recover the equation from one trajectory or abstain when evidence is insufficient. | 45 ordinary and 45 challenge starts |
| Active sampling | From the same challenge starts, choose where to prepare a probe relative to fixed sensors. | 32 choices per task, up to 10 purchases |
| Self-evolution and transfer | Compare a cold start with a frozen state developed on permitted source tasks. Reset state for each target. | 4 held-out families and separate parameter splits |

The two generators produce **7,316 trajectories**. The [core release](docs/design.md#trajectory-accounting) accounts for 6,350, including the [two-query feedback diagnostic](docs/feedback.md). The [expansion](docs/expansion.md) adds 966. These totals include candidate experiments and hidden tests. A method starts with one trajectory per task.

## Quick start

Use Python 3.12 and run the commands from the repository root. The three core examples require only NumPy and the included [small sample](sample_data/README.md). They run locally without model credentials.

```bash
python -m pip install -r requirements.txt
python -m examples.fixed_observation
python -m examples.active_sampling
python -m examples.transfer
```

- **Fixed observation** checks a hand-written heat equation. Its terms and signs match, while the coefficient has an 8.33% relative error.
- **Active sampling** opens one window of eight times and 16 sensors, spending one query for 128 readings.
- **Transfer** shows which phases can access source labels under each supervision track.

## A worked example

For one starting wave, advection and Korteweg–de Vries (KdV) give exactly the same observations. A new preparation shifts the wave relative to a fixed sensor array. The two laws predict slightly different speeds for this probe. The location determines how much of that difference the instrument sees.

![Three placements of a travelling probe and a chart of the resulting separation across all 32 positions.](figures/placement.png)

White marks indicate the sensor window. Teal bars reach the evidence threshold at the 1% noise scale. Bar positions denote physical shifts, whereas the session presents shuffled action IDs. The chart compares the two reference laws. [How placement and feedback work](docs/design.md)

## Operator expansion

When a simple equation fits the first observation, does the system need a new term? Each pair starts from the same field. In some trials the simpler law is the true law, so the benchmark can also measure unnecessary expansion.

| Mechanism | What the method needs to discover | Matched simpler law |
|---|---|---|
| E01 · Nonlinear diffusion | Two nonlinear terms with a shared coefficient | Constant diffusivity |
| E02 · Saturating reaction | A concentration in the denominator | Quadratic reaction, with a separate linear control |
| E03 · Sinusoidal reaction | A sine term | Linear reaction |

![Three pairs of laws produce nearly coincident profiles on weak starts and diverge under a stronger probe.](figures/expansion.png)

*Each panel shows the noise-free final field for a P1 development example. The upper row magnifies the weak response. The lower row shows a stronger pulse. Blue is the expanded law and orange is its primary control. Compare curves within each panel.*

Try the [scoring example](examples/operator_expansion.py) without generating any data. It shows how a cubic approximation can closely match a weak sine signal while missing the correct structure.

```bash
python -m pip install -r requirements-expansion.txt
python -m examples.operator_expansion
```

The [expansion protocol](docs/expansion.md) separates development from held-out profiles and tracks which operators a method proposes, activates and uses. Report these results separately from the core family averages.

## Build the full dataset

Allow **2 GB of free space** for both banks and their exports. Run the core commands after installing the quick-start requirements. Use fresh destinations for generated data and reports.

```bash
python -m apb build data
python -m apb export inputs
python -m apb verify --inputs inputs --report audit
python -m unittest discover -s tests -v
```

To add the expansion, install its dependencies and run the following commands. Only the fourth-order diagnostic (`order`) needs a built core. It reuses 20 core trajectories at two noise levels.

```bash
python -m pip install -r requirements-expansion.txt
python -m expansion build
python -m expansion verify
python -m expansion order
python -m unittest discover -s expansion/tests -v
```

The verifiers check splits, reference solutions, noise scaling and observable evidence. The tests also cover handouts, supervision boundaries, budgets, operator permissions and scoring. Tests that need generated data are skipped until the corresponding build exists.

**For evaluators.** Keep the generator, stable IDs, reference arrays and scoring process on the host. Pass only a single task's authorized observations and a temporary alias to each method. The repository contains reproducible benchmark infrastructure. Algorithm training, program isolation and model execution belong to the evaluator.

## Documentation

| Guide | Contents |
|---|---|
| [Benchmark design](docs/design.md) | Task relationships, acquisition protocol, static controls and references |
| [Nine PDEs](docs/equations.md) | Equations, parameter profiles, initial conditions and numerical methods |
| [Operator expansion](docs/expansion.md) | Three new mechanisms, matched controls, four comparison conditions and a fourth-order diagnostic |
| [Evaluation](docs/evaluation.md) | Evidence-aware recovery, overclaiming, coefficient error and averaging |
| [Generalization](docs/generalization.md) | ID/OOD tests, frozen prediction and source permissions |
| [Two-query feedback](docs/feedback.md) | Four known candidates and the adaptive decision tree |
| [Reproduction](docs/reproduction.md) | Data layout, seed controls, verification and figure generation |

[Core 2.2.0](apb/config.json) · [Expansion 1.0.0](expansion/config.json) · [Operator policy 1.1](expansion/arms.json) · [Examples](examples) · [Core tests](tests) · [Expansion tests](expansion/tests)
