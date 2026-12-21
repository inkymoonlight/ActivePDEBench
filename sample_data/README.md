# A small, reproducible heat field

The public file [heat.npz](heat.npz) contains a single trajectory with two sinusoidal modes on a periodic interval. It uses a separate tutorial seed (813142) and is excluded from the benchmark counts. The diffusion coefficient is 0.12. The higher frequency decays nine times as fast as the fundamental.

| Key | Shape | Contents |
|---|---|---|
| `x` | (256,) | Positions on $[0,2\pi)$, omitting the repeated endpoint |
| `t` | (101,) | Times from 0 through 1 at increments of 0.01 |
| `u` | (101, 256) | State values in time-first order, including the prepared field in row 0 |

All arrays use float64. The archive has no pickled objects, derivatives or label arrays.

From the repository root, run `python -m examples.make_sample` to regenerate the file from its [analytical formula](../examples/make_sample.py). Run `python -m examples.fixed_observation` to check a hand-written equation against this example.

## Two more core examples

The [in-memory demo](../examples/_demo.py) pairs second- and fourth-order diffusion. For the initial single-frequency field, both equations predict the same decay. The 32 candidate preparations shift a small localized perturbation to different positions relative to a fixed sensor array. The demo reuses the benchmark's session, budget and supervision interfaces.

| Command | What to inspect |
|---|---|
| `python -m examples.active_sampling --action 7` | A single selection reveals eight times at 16 positions. Choose any integer from 0 to 31. |
| `python -m examples.transfer` | Only the source-labelled track exposes a source equation. Both tracks keep validation and target equations hidden. |

After generating a complete dataset, append `--data data` to either command to inspect observations and access rules on the local build.

## Optional operator expansion

The [fourth example](../examples/operator_expansion.py) uses synthetic fields generated in memory. Install the [expansion dependencies](../requirements-expansion.txt) and run `python -m examples.operator_expansion` to check equivalent expressions, a shared coefficient and a cubic approximation to a sine response.
