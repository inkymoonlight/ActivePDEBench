# When the second query depends on the first

The feedback diagnostic isolates one question. With exactly two new experiments, can a method use the first response to choose a more informative second experiment?

The host supplies four candidate PDEs with known coefficients and a common initial observation. Each law predicts exactly the same initial decay. A method can commit to both queries up front or choose its second query after observing the first. Under the noiseless protocol, any fixed pair leaves at least two candidates indistinguishable. A feedback policy can distinguish all four.

![A first probe at wavenumber 2 separates A and B from C and D. A second probe at 3 resolves A versus B, while 4 resolves C versus D.](../figures/feedback.png)

## What the method can observe

Each of five coefficient scales defines four possible truths, giving 20 target tasks. Within a scale the host uses the same 256-point periodic grid on $[0,2\pi)$, 101 frames on $[0,3]$, initial field, candidate list and shuffled action order for every possible truth.

- **Start.** Observe a single sinusoid of wavenumber 1 as it decays.
- **Actions.** Select one of 32 prepared fields per query. Each wavenumber from 1 through 4 has eight phase shifts. All fields have zero mean and unit spatial RMS. Every action can be used at most once. The host returns the full spatial field at the 100 subsequent times.
- **Budget.** Report at zero, one and two additional queries. A single action may excite only its designated frequency. Methods receive the action pool after the initial decision.
- **Isolation.** The host withholds the true label and unpurchased trajectories. Each target starts with an independent method state. Ten separate holdouts per truth combine modes 1–5 for frozen prediction checks.

The diagnostic contains $5\times4\times(1+32+10)=860$ trajectories. The four truths at each scale form a matched group. Report this task separately from the [nine-equation discovery benchmark](equations.md).

## Why feedback can help

Each table cell lists candidates that have identical noiseless responses to that query. The starting phase is known and does not change the grouping.

| Wavenumber | Response groups | What the query tells us |
|---:|---|---|
| 1 | {A, B, C, D} | All candidates remain possible. |
| 2 | {A, B}, {C, D} | Which pair contains the truth? |
| 3 | {A}, {B, C, D} | Is A the truth? |
| 4 | {A, B, C}, {D} | Is D the truth? |

**Precommitted queries.** Choosing 2 and 3 leaves C and D tied. Choosing 2 and 4 leaves A and B tied. Choosing 3 and 4 leaves B and C tied. Including 1 or repeating a frequency yields at most two groups.

**Adaptive queries.** Choose 2 first. If the response matches A and B, choose 3. If it matches C and D, choose 4. Each branch ends in a unique candidate.

With a uniform prior and noiseless readings, a fixed pair produces at most three distinct outcomes. A method forced to select one label can therefore be correct on at most three of four equally likely truths in expectation (75%). A method that reports a single label only when uniquely supported can do so for at most two of four truths (50%). The adaptive tree admits four unique outcomes. These are theoretical bounds on the information available under the specified action space.

### Separate 1% noise check

The noiseless panel is the primary diagnostic. The optional noise panel repeats the same 20 targets with independent Gaussian measurement errors scaled to 1% of the initial field's spatial standard deviation. Scores use the joint separation threshold in the [evaluation protocol](evaluation.md). Report noisy recovery and overclaim rates separately. The noiseless tree alone cannot establish how well an algorithm handles measurement error.

## Constructing the four laws

The generator defines $u_t=-sP(-\partial_{xx})u$ with scale $s=m/2^{20}$, where $m$ takes the values $4,3,5,6,7$ in profile order. Each row gives the coefficients of $P(z)$ in ascending powers of $z$.

| Law | Constant | $z$ | $z^2$ | $z^3$ | $z^4$ |
|---|---:|---:|---:|---:|---:|
| A | 179200 | 0 | 0 | 0 | 1 |
| B | 150528 | 37632 | −9408 | 448 | 1 |
| C | 215040 | −38080 | 2240 | 0 | 1 |
| D | 209280 | −30240 | 0 | 160 | 1 |

For a prepared field $\sqrt{2}\sin(kx+\phi)$, the response is

$$
u(x,t)=\sqrt{2}\sin(kx+\phi)\exp[-sP(k^2)t].
$$

Equality of decay rates is therefore sufficient for equality of the entire record. The factors below show which rates coincide when $k^2$ equals 1, 4, 9 or 16.

$$
\begin{aligned}
P_B-P_A &= 448(z-1)(z-4)(z-16),\\
P_C-P_B &= -448(z-1)(z-9)(z-16),\\
P_D-P_C &= 160(z-1)(z-4)(z-9).
\end{aligned}
$$

The [generator and validation code](../apb/sequential.py) verify positive decay for all nonnegative $z$, group equal rates before constructing arrays, and reconstruct trajectories from the physical PDE coefficients. This prevents floating-point differences from splitting a true tie.

**Scope.** The bounds depend on four known candidates, equal prior weights and single-frequency actions. Allowing a mixture of frequencies in one query can collapse the decision tree. Three observed frequencies, including the start, also provide too few constraints to recover five free polynomial coefficients in general.

This diagnostic gives the method all candidate equations. To test whether a method can introduce a missing higher derivative, use the [second-to-fourth-order comparison](expansion.md#from-second-to-fourth-order).

[Benchmark design](design.md) · [Generalization](generalization.md) · [Project overview](../README.md)
