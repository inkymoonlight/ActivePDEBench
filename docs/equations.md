# Core equations and initial conditions

[Overview](../README.md) · [All 20 configurations](catalog.md) · [Three expansion mechanisms](expansion.md) · [Parameter splits](generalization.md)

Two diffusion laws can produce the same movie. Prepare a single spatial frequency $k$ and both heat diffusion with coefficient $D$ and fourth-order diffusion with coefficient $D/k^2$ give

$$
u(x,t)=A\sin(kx+\phi)\exp(-Dk^2t).
$$

Recording the wave more often cannot distinguish those two laws. Adding a localized pulse to the preparation introduces other frequencies. The benchmark asks where to place that pulse so the difference reaches a fixed sensor array.

![Two coincident profiles for a single mode and two separated curves for a mixture.](../figures/ambiguity.png)

Both panels show the final frame at profile P1. On the left the curves coincide at every time. On the right, the same four-mode initial field evolves differently under the two laws. These are two independent starting conditions. The active placement task uses a separate pool of shifted probes.

## Nine equations on a shared grid

Each scalar field has 256 equispaced positions on $[0,2\pi)$ with periodic boundaries and 101 frames on $[0,1]$, including the initial state. Arrays index time before space. The table gives the right-hand side of $u_t$ in these coordinates. Family labels govern transfer splits. Mechanism pairs govern ambiguity checks and can cross families.

| Family | Equation | Right-hand side | Physical effect |
|---|---|---|---|
| F1 · Diffusion | Heat | $D u_{xx}$ | Smooths spatial variation. |
| F1 | Fourth-order diffusion | $-(D/k^2)u_{xxxx}$ | Damps short wavelengths especially strongly. |
| F2 · Transport | Advection | $-a c u_x$ | Translates a profile at constant speed. |
| F2 | Advection–diffusion | $D u_{xx}-Uu_x$ | Translates and broadens the profile. |
| F2 | Viscous Burgers | $D u_{xx}-u u_x$ | Local amplitude affects transport speed. |
| F3 · Reaction–diffusion | Linear reaction–diffusion | $D u_{xx}+r u$ | Growth remains proportional to concentration. |
| F3 | Fisher–KPP | $D u_{xx}+r u(1-u)$ | Growth slows near unit concentration. |
| F4 · Higher-order evolution | Korteweg–de Vries (KdV) | $-(6a/H)u u_x-a u_{xxx}$ | Dispersion and nonlinear transport can sustain travelling waves. |
| F4 | Kuramoto–Sivashinsky (KS) | $-(10/16)u u_x-(10/16^2)u_{xx}-(10b/16^4)u_{xxxx}$ | Long waves grow while short waves decay. |

The wave scale is $H=0.1$. The KS coefficients follow from scaling a spatial period of $32\pi$ and a duration of $10$ to the common grid.

## Parameter profiles

Read each row within a mechanism pair. For example, in P2 the heat coefficient is $0.05$ and the fourth-order term has coefficient $-0.05/2^2=-0.0125$. The three columns containing $D$ apply to different pairs. The [configuration](../apb/config.json) fixes all values and the [generator](../apb/design.py) converts them to signed coefficients.

| Profile | Diffusion $(D,k)$ | Advection / KdV $(a,q)$ | Transport $(D,U)$ | Reaction $(D,r)$ | KS $b$ |
|---|---|---|---|---|---:|
| P1 | 0.10, 1 | 0.054, 0.55 | 0.10, 1.00 | 0.10, 0.40 | 1.00 |
| P2 | 0.05, 2 | 0.045, 0.56 | 0.07, 0.75 | 0.075, 0.25 | 0.90 |
| P3 | 0.14, 2 | 0.067, 0.51 | 0.13, 1.10 | 0.14, 0.50 | 1.15 |
| P4 | 0.08, 1 | 0.059, 0.54 | 0.085, 0.90 | 0.09, 0.32 | 1.05 |
| P5 | 0.19, 1 | 0.081, 0.58 | 0.055, 1.25 | 0.05, 0.65 | 0.75 |
| P6 | 0.036, 2 | 0.040, 0.54 | 0.063, 0.60 | 0.065, 0.18 | 0.82 |
| P7 | 0.045, 2 | 0.073, 0.55 | 0.15, 1.20 | 0.155, 0.60 | 1.25 |
| I1 | 0.088, 1 | 0.052, 0.55 | 0.082, 0.82 | 0.08, 0.29 | 0.95 |
| I2 | 0.119, 2 | 0.056, 0.54 | 0.093, 0.94 | 0.105, 0.36 | 1.02 |
| I3 | 0.105, 2 | 0.062, 0.525 | 0.115, 1.065 | 0.128, 0.46 | 1.105 |

P1–P5 form the core. The [generalization protocol](generalization.md) pairs I1–I3 with P5–P7 for parameter tests. All ten profiles together give 90 physical systems.

## Ordinary starts and challenge starts

Every system has four ordinary starts, four challenge starts, 32 probe trajectories and ten standard holdouts. Ordinary starts typically combine harmonics 1–4 with random phases and amplitudes. KS uses seven distinct modes from 1–20. Standard holdouts use fresh draws. The [shifted initial fields](../apb/shift_fields.py) use modes 1, 2, 5 and 6 for all nine equations.

| Pair | Challenge start | How a new preparation changes the evidence |
|---|---|---|
| Heat / fourth-order diffusion | Single harmonic $k$ | A local pulse excites modes with different decay rates. |
| Advection / KdV | Periodic travelling wave with the same speed under both laws | A uniform offset changes the KdV speed. |
| Advection–diffusion / Burgers | Small perturbation around the background $U$ | A stronger pulse exposes amplitude-dependent transport. |
| Linear reaction–diffusion / Fisher–KPP | Very low concentration | A larger pulse makes saturation easier to measure. |
| KS | Small, long waves | Broader frequency content excites higher derivatives. |

The first two pairs share identical challenge records. The next two are close under the reference noise model. KS is a weak-signal stress case with no registered rival. The 32 positions are translations of one probe on the periodic grid. Their usefulness depends on the sensor window. Full-domain observations have equal pairwise separation across shifts.

### How the two wave laws match

The generator builds a periodic profile from 80 cosine modes and computes its speed from the first harmonic of the travelling-wave identity $3f^2+f''-cf=\mathrm{constant}$.

$$
f(x)=\sum_{n=1}^{80} h_n\cos(nx),\qquad
h_n=\frac{4nq^n}{1-q^{2n}},\qquad
c=\frac{6\langle f(x)^2\cos x\rangle_x}{h_1}-1.
$$

Here the brackets denote the spatial grid average. Both records translate $Hf$ at speed $ac$. With a pedestal $\delta=0.00030$, the KdV speed increases by $6a\delta/H$ while the advection speed stays fixed. Sharing the translation computation prevents tiny solver differences from revealing the label. The [numerical checks](../apb/validation.py) compare the truncated-wave construction with a refined integration.

## Numerical generation

The [periodic solver](../apb/numerics.py) advances linear modes by exponentiation. For nonlinear terms it uses fourth-order exponential time differencing (ETDRK4) with $3/2$ padding for quadratic products. Between stored frames, ordinary nonlinear runs take two steps, except KdV, which takes twelve. Shifted KS runs take four. Special single-mode decay and travelling-wave records use the formulas above.

Grid refinement and exact-solution checks measure numerical consistency. The [evaluation rules](evaluation.md) assess how much evidence the available readings provide against the registered alternatives.

[Benchmark design](design.md) · [Two-query feedback task](feedback.md) · [Project overview](../README.md)
