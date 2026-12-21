# From a fixed record to a new experiment

[Overview](../README.md) · [Equations](equations.md) · [Scoring](evaluation.md) · [Transfer splits](generalization.md)

Suppose a wave moves at constant speed. Linear advection can explain the observation. A nonlinear dispersive law can produce the same travelling wave. A longer recording of that wave alone may leave both explanations intact. ActivePDEBench gives a method a limited budget to prepare new initial fields and observe their effects.

```mermaid
flowchart TD
    A["9 equations × 5 core profiles"] --> B["45 physical instances"]
    B --> C["45 ordinary starts"]
    B --> D["45 challenge starts"]
    C --> E["Fixed observation · 90 starts"]
    D --> E
    D --> F["Active placement · 45 starts"]
    G["Permitted source and validation tasks"] --> H["Freeze state before target access"]
    H --> I["Transfer · 4 held-out families"]
    C --> I
    D --> I
```

The same challenge start appears in three views. At budget zero, every method gets the same initial observation. After the first decision is locked, an active method can inspect the possible preparations and request measurements. Transfer compares independent starts from different frozen histories on the same targets.

## What a task contains

One physical instance fixes an equation, its coefficients, a time interval and a periodic spatial grid. Each prepared field generates a trajectory. A task chooses a starting trajectory and specifies the observations, noise and query budget. Multiple views of an instance are correlated.

| Family | Equations | Core instances | Ordinary starts | Challenge starts |
|---|---|---:|---:|---:|
| F1 · Diffusion | Heat, fourth-order diffusion | 10 | 10 | 10 |
| F2 · Transport | Advection, advection–diffusion, viscous Burgers | 15 | 15 | 15 |
| F3 · Reaction–diffusion | Linear reaction–diffusion, Fisher–KPP | 10 | 10 | 10 |
| F4 · Higher-order evolution | Korteweg–de Vries, Kuramoto–Sivashinsky | 10 | 10 | 10 |
| **Total** | **9** | **45** | **45** | **45** |

The 45 challenge starts include 20 with exactly matching rival observations, 20 with small differences at the 1% noise reference, and five weak-signal KS starts. Each matched pair uses both equations as possible truths, sharing the prepared fields and measurement noise. The pairing tests whether an algorithm can withhold a unique answer until its evidence is sufficient. KS is scored as a separate stress case.

## Active placement at fixed sensors

Choose one of 32 cyclic translations of a probe. Each placement has the same energy and Fourier magnitudes. A fixed aperture observes the wave at 16 positions and eight times from 0.50 to 0.92. The window can cross the periodic seam, so the host returns increasing, unwrapped coordinates. The method chooses where to prepare the field. The instrument stays fixed.

![The same translated wave crosses a fixed aperture for some shifts. Bars show how far two predicted responses separate at each of 32 possible shifts.](../figures/placement.png)

The heatmaps show the **advection** solution for profile P1 with three probe placements. White squares mark the measurement window around $x=\pi$. Bars compare advection and KdV predictions inside that window at a noise scale of 1%. Teal bars reach the [joint separation threshold](evaluation.md). The horizontal axis uses physical translation steps. Public action numbers are shuffled in a trial. This figure shows the information available under the two laws, independent of any selection policy.

The full-domain control returns all 256 positions at all 100 subsequent times. Translation preserves total separation across this grid. Report it separately from the window protocol. Keep the stationary growth cases in the comparison even when a simple sensor-aware heuristic is strong.

### Controls

The [control functions](../apb/controls.py) provide six static orderings. `uniform_random` samples a permutation. `max_std`, `broadband` and `spectral_outlier` rank spatial or spectral features. `space_filling` covers distinct preparations. `sensor_energy` uses the public sensor positions. To isolate the value of feedback, compare a policy that commits to its order in advance with the same policy allowed to revise the next action after each response. Align initial decisions, budgets and refitting opportunities.

The [two-query diagnostic](feedback.md) addresses a different decision. It changes the excitation frequency in a finite set of four known candidate equations, with a structural reason for the first response to matter.

## Reproducible access

Run these snippets from the repository root after [building the benchmark](../README.md#build-the-full-dataset).

```python
from apb.dataset import Bank

bank = Bank()
core = bank.ids("fixed")
active = bank.ids("active")
assert len(core) == 90 and len(active) == 45
assert set(active) <= set(core)

session = bank.open(active[0], budget=1, noise=1)
first = session.handout(first_only=True)
assert set(first["initial"]) == {"x", "t", "u"}
# In an evaluation, lock the method's initial submission here.
pool, meta = session.pool(), session.public()
assert pool.shape == (32, 256)
assert len(meta["sensor_x"]) == 16
```

Keep the session, task keys, generator, reference coefficients, seeds and unopened data in a trusted host. Give each method a fresh process, a temporary alias and copies of its permitted arrays. The generator is reproducible and the underlying data are accessible to the repository owner. File and process isolation are the evaluator's responsibility. Each target starts with fresh state. An official score is available only after submission.

## Trajectory accounting

| Component | Calculation | Trajectories |
|---|---|---:|
| Core profiles P1–P5 | 45 instances × 50 | 2,250 |
| Extra profiles P6–P7 and I1–I3 | 45 instances × 50 | 2,250 |
| Shifted initial conditions | 90 instances × 11 | 990 |
| Two-query feedback | 5 scales × 4 truths × 43 | 860 |
| **Core release 2.2.0** | | **6,350** |
| [Operator expansion](expansion.md) | 21 law and profile combinations × 46 | 966 |
| [Additional 1D physics](physics.md) | 4 mechanisms × 3 profiles × 2 truths × 46 | 1,104 |
| [2D physics](physics.md) | 4 laws × 3 profiles × 7 | 84 |
| **All three generators** | | **8,504** |

Each set of 50 contains four ordinary starts, four challenge starts, 32 probes and ten holdouts. One ordinary start and one challenge start per core instance define the main panel. The other starts provide additional observations from those same physical instances. A shifted set contains one reserved rediscovery start and ten additional prediction holdouts. Only I1–I3 shifted starts enter the main rediscovery comparison. The other 63 are sealed reserves.

An independent trajectory changes the physical initial state. A measurement repeat changes the noise draw on an existing trajectory. An algorithm repeat keeps those observations fixed and changes the algorithm seed. The [data and reproducibility guide](reproduction.md) details the corresponding plan fields.

## Background

- The distinction between a travelling wave and its possible governing equations is illustrated in Figure 3 of [Rudy et al., *Data-driven discovery of partial differential equations*](https://pmc.ncbi.nlm.nih.gov/articles/PMC5406137/).
- [MDBench](https://arxiv.org/abs/2509.20529) provides a reference for evaluating model discovery on canonical systems. [PDEBench](https://arxiv.org/abs/2210.07182) provides related forward simulation tasks.
- The nonlinear solver uses exponential time differencing. See [Kassam and Trefethen, *Fourth-Order Time-Stepping for Stiff PDEs*](https://doi.org/10.1137/S1064827502410633).

The [core generator](../apb/design.py) uses the [v2.2 configuration](../apb/config.json). The [expansion generator](../expansion/design_ext.py) uses a [separate configuration](../expansion/config.json). The fourth-order comparison selects existing core trajectories and adds no arrays.

The [physics generator](../physics/design.py) adds eight [configurations](catalog.md). Its transfer plans reuse existing rows. The core folds, known-candidate feedback task and operator permissions are unchanged.
