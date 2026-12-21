# When should a discovery method expand its operator library?

[Overview](../README.md) · [Core equations](equations.md) · [Build instructions](reproduction.md#build-the-operator-expansion) · [Evaluation](evaluation.md) · [Feedback diagnostic](feedback.md)

An unfamiliar observation can expose a missing mathematical operator. It can also come from a familiar law under a different initial condition. The expansion benchmark measures both decisions. Can a method recover a law that requires a new term? How often does it activate extra tools when the original library is sufficient?

## Three mechanisms and their controls

Each row gives the right-hand side of $u_t$. A matched block alternates which law generates the observations. All laws in that block share the prepared fields, probe order, sensor locations and measurement noise draws.

| Task | Expanded law | Primary negative control | What changes |
|---|---|---|---|
| E01 · Nonlinear diffusion | $D u_{xx}+b u u_{xx}+b u_x^2$ | $(D+bU)u_{xx}$ | Diffusivity depends on the state. The control uses its value at background $U$. |
| E02 · Saturating reaction | $D u_{xx}+ru/(1+ku)$ | $D u_{xx}+ru-rku^2$ | The quadratic approximation loses the saturation behavior of the rational term. |
| E03 · Sinusoidal reaction | $D u_{xx}+r\sin(u)$ | $D u_{xx}+ru$ | At small amplitudes, the sine term closely follows the linear reaction. |

E02 also includes a linear rival $D u_{xx}+ru$. All three possible truths enter the evidence check. Report the extra linear control separately to give each mechanism equal weight in the primary comparison.

![Final profiles of the three laws and their controls on weak and strong fields.](../figures/expansion.png)

*P1, clean fields at $t=1$. Each column compares the expanded law (blue) and the primary control (orange). The top panels magnify weak responses. The lower panels show the full amplitude of a stronger probe. All three use the same periodic domain as the core.*

Run `python -m expansion build` from the repository root to generate `expansion_data/`. The [configuration](../expansion/config.json) assigns three profiles to each mechanism. Use **P1 for development** and freeze methods before evaluating **P2 and P3**. Restore the same starting state for each target and keep paired observations together in uncertainty estimates. Each mechanism has only two held-out profiles.

| Parameters | P1 · development | P2 · held out | P3 · held out |
|---|---|---|---|
| E01 · $D,b,U$ | 0.075, 0.040, 0.28 | 0.090, 0.055, 0.32 | 0.115, 0.065, 0.25 |
| E02 · $D,r,k$ | 0.090, 0.30, 1.10 | 0.070, 0.21, 0.95 | 0.115, 0.43, 1.22 |
| E03 · $D,r$ | 0.090, 0.30 | 0.070, 0.21 | 0.115, 0.43 |

Each law and profile contributes 46 trajectories on the shared 101 × 256 time–space grid. These comprise two ordinary starts, two weak starts, 32 probe responses, five standard holdouts and five amplitude-shifted holdouts. Nine expanded configurations contribute 414 trajectories, nine primary controls contribute 414 and three extra controls contribute 138. The **966 trajectories** share 414 distinct preparations.

The [solver](../expansion/numerics_ext.py) uses Fourier modes with ETDRK4 time stepping for nonlinear laws and exact mode evolution for linear laws. The [verifier](../expansion/verify_ext.py) recomputes all trajectories with 512 spatial points and twice as many internal time steps, then checks relative L2 error on the original grid against a tolerance of $10^{-5}$.

## Observations and generalization

The main panel uses the first ordinary and first weak start per configuration. Both have a fixed-observation score. Only weak starts allow additional purchases. Lock the initial submission before revealing the pool. Report checkpoints at 0, 1, 2, 3, 5 and 10 purchases. Each action translates one pulse by a multiple of eight grid cells. All placements preserve energy and Fourier magnitudes. A fixed aperture returns eight times at 16 adjacent locations, or 128 readings per purchase. Include a sensor-aware static control because proximity alone can be informative.

The main noise levels are 0% and 1%, with 5% reported separately. Gaussian noise scales with the spatial standard deviation of the prepared field. Its initial frame is exact. The [host](../expansion/evaluation_ext.py) checks the nearest registered rival using only acquired positions. A noisy trial remains ambiguous below joint separation 2. A clean trial remains ambiguous when the largest per-probe relative RMS difference is below $10^{-6}$. These thresholds apply to the registered laws at their specified coefficients.

For frozen prediction, keep the submitted equation, coefficients and solver fixed. Compare the five standard and five out-of-distribution (OOD) trajectories separately. The shift concerns the **initial absolute peak**. For example, E03 probes peak at 2.30–2.50 across profiles, while OOD peaks span 3.20–3.80. Report valid integrations and median NMSE for each set. A polynomial approximation may predict a waveform accurately while missing the generating mechanism.

## Scoring and operator permissions

Submit an explicit right-hand side with numerical coefficients as a string or a mapping from terms to coefficients. For example, `0.5*u/(1+2*u)` and `0.25*u/(0.5+u)` represent the same reaction. The [symbolic scorer](../expansion/scoring_ext.py) expands derivatives, normalizes affine denominators and recognizes sine parity. It cross-checks the original and normalized expressions on five clean standard holdout preparations. E02 counts the rational term once and records its internal parameter $k$ for coefficient evaluation.

A structural hit requires matching effective terms and coefficient signs after combining terms and retaining coefficients of magnitude at least $10^{-10}$. A certified hit also requires sufficient evidence. Count incorrect submissions and unique claims under ambiguity as a union. The [scoring example](../examples/operator_expansion.py) illustrates how structural and numerical agreement can differ.

For E01, the flux $\partial_x((D+bu)u_x)$ implies equal coefficients on $u u_{xx}$ and $u_x^2$. If both appear, report whether their absolute difference divided by the larger absolute coefficient is at most 5%. Report the eligible count. This check is independent of structure recovery and parameter accuracy.

The [four conditions](../expansion/arms.json) share one 17-term catalogue including distractors.

| Condition | Initial terms | Can activate additions? |
|---|---:|---|
| Fixed-Restricted | 7 | No |
| Fixed-Complete | 17 | No |
| Ours w/o Evolution | 7 | No |
| Ours-Full | 7 | Yes |

These are comparison conditions. The host provides permissions and scoring. Evaluators supply the discovery methods. Use the same searcher for both fixed conditions. Match the two adaptive-system variants on backbone, memory, sampling rule and compute limits, changing only access to new terms. The scope of the test is adaptation within the registered catalogue.

Policy 1.1 [audits](../expansion/operator_protocol.py) proposals, activations and subsequent use. Keep evidence references and original submissions. Composite terms require authorized generators at the time of use. The host must also enforce access during search. The evaluator records terms outside the catalogue, treats policy violations as failures and retains the raw score for diagnosis.

Use [`summarize`](../expansion/evaluation_ext.py) separately for every arm, noise level, split, budget cap and checkpoint. Divide confirmed negative-control events by **all planned controls** and report unknown counts. For example, one false acceptance and one missing run give 1/2 confirmed false acceptances and one unknown. Failed runs cannot establish the absence of expansion. Proposal and activation rates apply only to the adaptive condition.

## From second to fourth order

After the core build, `python -m expansion order` creates `order_protocol/` from existing ordinary multifrequency heat and fourth-order diffusion starts. The 40 conditions cover 20 trajectories at two noise levels, including 24 target conditions. The restricted arms begin at second order. The adaptive arm can request fourth-order differentiation. This task evaluates operator access at zero additional purchases. The separate [two-query diagnostic](feedback.md) supplies all four candidate equations in advance to test feedback-dependent experiment selection.

For this comparison use the [core host](../apb/dataset.py) with `supervision="unlabelled"`. The 40 rows of `restricted_order.csv` contain 12 source conditions, four validation conditions, 12 ID targets and 12 parameter OOD targets. Withhold truth and official scores during development and validation. Preserve the matched clusters when estimating uncertainty.

Use the [core scorer](../apb/evaluation.py) for the locked submission and apply [`audit_arm`](../expansion/operator_protocol.py) to the logged events and normalized terms. Mark heat as the negative control. The core scorer accepts polynomial submissions. If reporting a second assessment with the expanded syntax, declare it in advance and keep the two scores separate.
