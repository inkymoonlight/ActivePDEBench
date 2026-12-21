# ActivePDEBench · 20 configurations

[English overview](../README.md) · [中文首页](../README_CN.md) · [Machine-readable list](../physics/catalog.json)

A configuration is a discovery target in one spatial dimension setting. The catalogue counts each of Burgers, Allen–Cahn and advection–diffusion–reaction twice, once in 1D and once in 2D. Extra initial conditions, matched controls, parameter profiles and noise repeats do not increment the count. The [two-query diagnostic](feedback.md) is a separate four-candidate identification task.

每个编号对应一种方程在一个空间维度下的发现任务。同一方程的不同维度单列。参数变化、噪声重测、配对对照和反馈专项不增加编号。

| ID | Dimension | Target | Key | Physical feature |
|---|---|---|---|---|
| 01 | 1D | Heat | heat | Constant diffusion |
| 02 | 1D | Fourth-order diffusion | hyperdiffusion | Scale-dependent damping |
| 03 | 1D | Advection | advection | Translation |
| 04 | 1D | Advection–diffusion | advdiff | Translation and smoothing |
| 05 | 1D | Viscous Burgers | burgers | Nonlinear transport |
| 06 | 1D | Linear reaction–diffusion | linear_rd | Linear growth |
| 07 | 1D | Fisher–KPP | fisher | Saturating quadratic growth |
| 08 | 1D | Korteweg–de Vries | kdv | Nonlinear dispersive waves |
| 09 | 1D | Kuramoto–Sivashinsky | ks | Instability and high-order damping |
| 10 | 1D | Nonlinear diffusion | E01 | Diffusivity varies with the field |
| 11 | 1D | Rational reaction–diffusion | E02 | Variable denominator |
| 12 | 1D | Sinusoidal reaction–diffusion | E03 | Non-polynomial response |
| 13 | 1D | Allen–Cahn | ac | Cubic reaction |
| 14 | 1D | Advection–diffusion–reaction | adr | Linear drift and logistic growth |
| 15 | 1D | Cahn–Hilliard | ch | Fourth-order conserved dynamics |
| 16 | 1D | Spatially varying diffusion | vd | Diffusivity varies with position |
| 17 | 2D | Scalar Burgers | burgers2d | Nonlinear transport on two axes |
| 18 | 2D | Allen–Cahn | ac2d | Phase-field reaction on a plane |
| 19 | 2D | Advection–diffusion–reaction | adr2d | Two drift components and quadratic reaction |
| 20 | 2D | Navier–Stokes vorticity | ns2d | Nonlocal velocity and vorticity transport |

## Observation rights

| IDs | Fixed | Additional measurements | Transfer and prediction |
|---|---|---|---|
| [01–09](equations.md) | Ordinary and challenge | Challenge only | Core family and parameter splits, hidden initial fields |
| [10–12](expansion.md) | Ordinary and weak | Weak only | Operator audit and amplitude-shifted prediction |
| [13–16](physics.md) | Ordinary and weak | Weak only | Unlabelled source comparison and frequency-shifted prediction |
| [17–20](physics.md) | Ordinary | None | Frozen prediction on new fields, including a higher frequency band |

The paired dimensional comparison connects 05 to 17, 13 to 18 and 14 to 19. The Navier–Stokes configuration is a separate stress case. Report each panel using its registered denominator. A method's unsupported configurations must remain visible in coverage reports.

[RSI-PDEbench, Appendix B](https://arxiv.org/html/2611.14949v1#A2.T5) motivated broader mechanism and dimension coverage. These fields use local generators, periodic geometry and our own discovery protocols. Its templates and our configurations have different counting rules.
