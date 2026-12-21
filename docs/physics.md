# Additional physics panels

[Catalogue](catalog.md) · [中文说明](physics_CN.md) · [Build and verify](reproduction.md#build-the-physics-panels) · [Configuration](../physics/config.json)

Configurations 13–20 use deterministic synthetic fields on periodic domains. Each law has three coefficient profiles. P1 is for development. Seal the method before scoring P2 and P3. These are small held-out diagnostics with two profiles per law. Treat common initial fields, controls, noise levels and budget prefixes as related observations.

## Four 1D mechanisms

The [1D solver](../physics/one.py) records 101 equally spaced times from 0 through 1 and 256 positions on $[0,2\pi)$. The state is $u$. Each expression below gives the right-hand side of $u_t$.

| ID | Law | Simpler matched control | Mechanism at stake |
|---|---|---|---|
| 13 | $D u_{xx}+r(u-u^3)$ | $D u_{xx}+ru$ | Does the cubic reaction matter? |
| 14 | $-c u_x+D u_{xx}+r u(1-u)$ | $-c u_x+D u_{xx}+ru$ | Does the moving pulse expose a quadratic reaction? |
| 15 | $-\gamma u_{xxxx}-\kappa u_{xx}+\kappa (u^3)_{xx}$ | $-\gamma u_{xxxx}-\kappa u_{xx}$ | Can the method recover a nonlinear conserved flux? |
| 16 | $\partial_x((D+b g(x))u_x)$ | $D u_{xx}$ | Does a fixed spatial variation affect transport? |

| Parameters | P1 | P2 | P3 |
|---|---|---|---|
| 13 · $D,r$ | 0.075, 0.45 | 0.100, 0.60 | 0.050, 0.32 |
| 14 · $D,c,r$ | 0.050, 1.0, 0.32 | 0.037, −1.6, 0.25 | 0.068, 1.4, 0.43 |
| 15 · $\gamma,\kappa$ | 0.010, 0.18 | 0.008, 0.15 | 0.0125, 0.22 |
| 16 · $D,b$ | 0.035, 0.0008 | 0.028, 0.0007 | 0.043, 0.0010 |

Every 1D method may use the prescribed feature $g(x)=((1+\cos x)/2)^{12}$ and its derivative. The method decides whether the terms are present and estimates the coefficients. This tests a known spatial basis. Discovering an arbitrary function of position is outside this protocol.

### Trajectories and controls

Each of the 24 law, profile and truth combinations contributes 46 trajectories. Slots are zero-based.

| Slots | Use |
|---|---|
| 0, 1 | Ordinary fixed observation and independent reserve |
| 2, 3 | Weak fixed or active start and independent reserve |
| 4–35 | Responses to the 32 translated probes |
| 36–40 | Five hidden prediction fields from modes 1–4 |
| 41–45 | Five hidden prediction fields from modes 5–8 |

Both members of a pair use the same initial fields and observation randomness. Ordinary and hidden starts follow the same amplitude rule across mechanisms. Their mean is 0.31 and their one-sided harmonic amplitudes sum to 0.30. Mode weights and phases are independently drawn. The weak AC, ADR and CH trials have small amplitudes. For spatially varying diffusion the weak pulse starts near $\pi$, far from the variation around zero. Reducing the amplitude of a linear solution alone would preserve separation relative to the noise scale.

A method first submits an equation or abstains. It can then see 32 shuffled translations of a single pulse, spaced eight cells apart with equal energy and Fourier magnitudes. A purchase returns frames 50, 56, 62, 68, 74, 80, 86 and 92 on 16 consecutive positions centred at zero. The unwrapped coordinates run from grid indices −8 through 7. Treat these samples as a local window and compare values at these coordinates. The [core projection](../apb/observation.py) accepts a full simulated trajectory. Static sensor-aware policies remain relevant because some pulses barely move.

### Evidence thresholds

For each preparation, let $s$ be the spatial standard deviation of its known first frame. Later observations receive independent Gaussian noise of standard deviation $r s$, using $r=0$ and $0.01$ in the primary panel and $0.05$ in a separate stress panel. The evidence rule uses the [core distances](evaluation.md#score-a-decision) on acquired values only. A noisy observation is unresolved if the joint distance is below 2. For clean data the maximum per-acquisition relative RMS must reach $10^{-6}$. The nearest registered alternative determines ambiguity. This check is conditional on the registered alternatives and parameters.

At 1% noise the [verifier](../physics/verify.py) requires ambiguity for every primary weak start and confirms that at least one window resolves it and at least one does not. These conditions are tested on the reference fields. They make no claim about the success rate of any discovery method. A weak start can be informative when measured exactly. A 5% trial can remain unresolved after a purchase.

## Four 2D mechanisms

The [2D solver](../physics/two.py) uses a 64 × 64 periodic grid on $[0,2\pi)^2$ and 33 frames over $[0,1]$. Arrays follow time, y, x order. In the table $\Delta u=u_{xx}+u_{yy}$. All targets use the single symbol $u$.

| ID | Right-hand side | Parameters | P1 | P2 | P3 |
|---|---|---|---|---|---|
| 17 | $D\Delta u-c_x u u_x-c_y u u_y$ | $D,c_x,c_y$ | 0.085, 0.60, −0.32 | 0.105, −0.51, 0.43 | 0.070, 0.37, 0.55 |
| 18 | $D\Delta u+r(u-u^3)$ | $D,r$ | 0.085, 0.50 | 0.105, 0.42 | 0.070, 0.57 |
| 19 | $D\Delta u-c_x u_x-c_y u_y+r u(1-ku)$ | $D,c_x,c_y,r,k$ | 0.085, 0.60, −0.32, 0.36, 0.91 | 0.105, −0.51, 0.43, 0.31, 1.10 | 0.070, 0.37, 0.55, 0.42, 0.83 |
| 20 | $D\Delta u-v_x u_x-v_y u_y$ | $D$ | 0.040 | 0.055 | 0.030 |

For 20, $u$ is vorticity. A periodic zero-mean stream function satisfies $-\Delta\psi=u$. The velocity components are $v_x=\psi_y$ and $v_y=-\psi_x$, with zero mean flow. There is no forcing. The [public feature functions](../physics/features.py) allow **every** 2D method to compute these auxiliary fields from its own observed data. The velocity projection removes the mean and both Nyquist lines. No clean velocity labels are provided. For 19 the shared inputs are signed scalars, so the reaction is interpreted as a polynomial source.

All four laws share the same seven preparations at each profile. Slots 0 and 1 are ordinary and reserve starts. The three standard prediction fields use low modes with maximum coordinate frequency 1–3, and the two OOD fields use 4–5. Each law has three registered alternatives. The 2D task permits no new observations beyond the fixed trajectory.

![Common input and four clean P1 responses](../figures/physics.png)

## Data access and scoring

Run the following from the repository root after building the physics data. The example exercises a P1 session with abstention and one purchase.

```python
from physics.dataset import Bank

bank = Bank()
pid = bank.ids(split="active", phase="development", noise=1)[0]
s = bank.open_plan(pid)
packet = s.handout()
assert "pool" not in packet
s.lock(None)
pool = s.handout(first_only=False)["pool"]
assert pool.shape == (32, 256)
window = s.query(0)
assert window["u"].shape == (8, 16)
s.lock(None)
s.seal()
```

- Keep the [host](../physics/dataset.py), stable keys, candidate order, reference arrays, seeds and scores separate from method processes. Use copies of the permitted arrays and temporary aliases. Only the standalone [features](../physics/features.py) module is designed to be handed to a method. File and process isolation remains the evaluator's responsibility.
- Lock at purchases 0, 1, 2, 3, 5 and 10 before acquiring more data. Use `lock(None)` for abstention or `lock(None, failed=True)` for technical failure. At an early stop, lock the terminal decision and call `seal()`. The [evaluator](../physics/evaluation.py) accepts only sealed held-out sessions. The default checkpoint is the next registered budget at or above the actual cost. Later checkpoints require an explicit `stopped_early=True`. All results retain the actual prefix and measurement count.
- The [scorer](../physics/scoring.py) accepts a numerical explicit RHS, optionally prefixed by `u_t=`, or a mapping from terms to coefficients. Use `u_x`, `u_y`, `d_x`, `d_y`, `d_xx`, `lap(u)`, `g`, `g_x`, `vx` and `vy` where applicable. It expands products and combines terms before the $10^{-10}$ absolute cutoff. For example, `d_xx(u^3)` expands to `3*u^2*u_xx+6*u*u_x^2`. The 1:2 coefficient relation, equal variable-flux coefficients and equal 2D diffusion coefficients are separate 5% diagnostics.
- For a valid locked equation, the host can request `hidden_initials` and integrate the same coefficients without refitting. Report `rollout_errors` separately for `standard` and `ood`, including valid counts and median NMSE. A missing or failed integration remains in the denominator. The caller is responsible for ensuring arrays come from the recorded equation. The field comparison alone cannot verify solver provenance.
- For one method at a time, give `summarize` the full list of planned IDs, a mapping of completed IDs to records and a checkpoint. It rejects mixed dimension, split, budget or noise. Missing runs stay in the planned denominator. Signed support recovery and evidence-aware recovery are distinct. Coefficient error requires equal supports. Report controls separately, and use equal law weights within each role and truth kind. Do not pool with the core family averages.

## Transfer

The 252 plans contain 144 fixed 1D, 72 active 1D and 36 fixed 2D sessions, including development and stress rows. The 40-row `transfer.csv` selects positive fixed ordinary starts at 0% and 1% noise. Each noise level has four P1 sources in 1D, eight held-out 1D targets and eight held-out 2D targets. The 2D Burgers and NS sources are absent from this four-source 1D selection.

The optional `python -m physics bridge` index restricts the question to the three shared mechanisms. Per noise level it combines the core's 1D Burgers P1, 1D Allen–Cahn P1 and 1D ADR P1 as one unlabelled source pool, with six 2D targets in P2 and P3. Read the source row from the bank indicated by its `bank` column. Core rows use `apb.dataset.Bank.open_plan(plan_id, supervision="unlabelled")`. The host keeps mechanism labels private. Use a single source state for the six targets and reset it for each one.

For both studies, compare a cold start with the frozen source state on the same observations and algorithm seeds. Keep target compute limits identical. Report source cost separately, log retained updates and report paired changes in certified recovery. A target must never update the source state. These are references to existing tasks. The 2D grid, input law and coefficient settings can change together, so a gain measures transfer across these settings and does not isolate spatial dimension alone.

## Numerical qualification

The two [spectral solvers](../physics/etd.py) use periodic Fourier modes and exponential time differencing. Nonlinear products use padded grids. Only spatially homogeneous 1D laws may reuse translations. The verifier independently solves every preparation at twice the spatial resolution and with twice as many internal time steps. It requires relative trajectory error below $10^{-5}$ and checks applicable conservation, dissipation and input bounds. The host RNG seed is 52963075, with separate preparation seeds 10940621 and 1638425 for 1D and 2D.
