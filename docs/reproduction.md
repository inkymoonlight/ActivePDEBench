# Reproducing ActivePDEBench

[Overview](../README.md) · [中文说明](../README_CN.md) · [Design](design.md) · [Scoring](evaluation.md)

## Environment

Use Python 3.12 with [NumPy 2.3.5](../requirements.txt). A CPU is sufficient. The core build creates approximately 1.31 GB of reference arrays plus host indices, and the observation export adds about 64 MB. Allow 1.5 GB of free space for the core alone or 3 GB for all three banks and their exports. The [operator expansion](../requirements-expansion.txt) adds SymPy 1.14.0 and mpmath 1.3.0 for symbolic scoring.

Run commands from the repository root. A virtual environment keeps the dependencies local to the project.

```bash
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` in a POSIX shell, then install NumPy and check the examples.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p "test_examples.py" -v
```

The [example field](../sample_data/heat.npz) uses a tutorial seed. The equation in the example is hand-written. The three examples exercise the loader, scoring, budget and permission interfaces without calling a discovery model.

## Build and verify the core

```bash
python -m apb build data
python -m apb export inputs
python -m apb verify --inputs inputs --report audit
python -m unittest discover -s tests -v
```

Each output path must be new. You can reuse an existing build for further checks. For example, use `--report audit-repeat` for another verification. The tests that read a full bank expect the default `data/` location. For a different data directory, supply the global option before the command, as in `python -m apb --data alternate list fixed`.

| Path after generation | Contents |
|---|---|
| `data/private/` | 200 float64 arrays covering 6,350 trajectories. Shape order is trajectory, time, space. |
| `data/systems.json`, `tasks.json`, `splits.json` | Truth, starts, linked profiles and permissions used by the host |
| `data/inventory.csv` | One row per trajectory, including the file and row index |
| `data/plans.csv` | 5,898 rows of overlapping evaluation views, including development and optional repeats |
| `data/rollout_pairs.csv` | 900 matched positions, including 270 primary positions for frozen prediction |
| `inputs/` | Initial observations, candidate preparations and permitted geometry for clean examples |
| `audit/validation.json` | Population, split, numerical, ambiguity, budget and integrity checks |
| `audit/*.csv` | Per-system convergence, shifted fields, contrast diagnostics and plan counts |

The generated folders stay local. Keep labels, source manifests and unqueried observations on the trusted host. Stable filenames can reveal the task identity. Use `session.handout(first_only=True)` to issue a fresh, limited packet. Host-side checks enforce per-session access and budget. Separate processes and file permissions are required for blinded comparisons.

### Expected checks

- The core contains 45 physical instances. The extra profiles contribute another 45. The sequential diagnostic adds 20 matched worlds.
- Original and shifted initial fields are disjoint except for explicitly shared paired preparations. Numerical checks compare 630 standard trajectories and 990 shifted trajectories with solutions on a refined grid. The relative L2 tolerance is $10^{-5}$.
- Verification checks all 32 sensor offsets at three spatial and temporal strides. The sequential test checks the response partitions and reconstructs 860 trajectories directly from their coefficients.
- Each generated tree has a `checksums.json` manifest. The verifier checks files against it. For repeated builds in the same environment, compare the two manifest files as well. Platform-specific floating-point and line-ending differences may affect byte-level hashes.

## Build the operator expansion

The [expansion](expansion.md) has its own version and can be generated independently. Run the following commands from the repository root.

```bash
python -m pip install -r requirements-expansion.txt
python -m examples.operator_expansion
python -m expansion build
python -m expansion verify
```

The example uses hand-written expressions and needs no generated data. For a custom destination, use `python -m expansion build alternate_exp` and `python -m expansion verify --bundle alternate_exp --report audit_exp_repeat`.

Once `data/` contains the core build, create the second-to-fourth-order comparison and run the complete expansion test suite. Tests use the default bank locations.

```bash
python -m expansion order
python -m unittest discover -s expansion/tests -v
```

| Path after generation | Contents |
|---|---|
| `expansion_data/data/` | 21 arrays of 46 trajectories each, 414 distinct preparations and 189 plan rows |
| `expansion_data/inputs/` | Clean observation packets for 84 starts, including reserves |
| `audit_expansion/` | Validation summary, per-system refinement checks and pair diagnostics |
| `order_protocol/` | 40 core conditions, the four operator policies and a local core integrity record |

The order command verifies the [core reference](../expansion/core_reference.json) against the source files and task metadata, allowing for line ending differences. Each referenced array is checked against the local core manifest. Keep the generated directories on the trusted host.

To inspect a single development task, open a session from its plan. First issue the initial packet and lock the initial decision. The second packet exposes the 32 prepared fields. Selecting one action reveals just its sensor window.

```python
from expansion.dataset_ext import Bank

bank = Bank()
row = next(r for r in bank.plans.values() if r["phase"] == "development"
           and r["split"] == "active" and r["noise_percent"] == "1")
session = bank.open_plan(row["plan_id"])
initial = session.handout()
assert "pool" not in initial and initial["initial"]["u"].shape == (101, 256)
# In an evaluation, lock the method's initial decision here.
packet = session.handout(first_only=False)
assert packet["pool"].shape == (32, 256)
assert session.query(0)["u"].shape == (8, 16)
```

## Build the physics panels

The [physics panels](physics.md) require NumPy alone. The list command also works before generation.

```bash
python -m physics list
python -m physics build
python -m physics verify
python -m physics bridge
python -m unittest discover -s physics/tests -v
```

The optional `bridge` command expects the core in `data/` and writes `physics_bridge/cross_dimension.csv`. It reads the core's Burgers source and preserves its observation seeds. Supply `--core PATH` for an alternate core and `--out PATH` for a fresh index. The build accepts a destination argument. Both verify and bridge accept `--bundle PATH`. Use `--report PATH` to repeat verification with a new report directory.

| Path | Host contents |
|---|---|
| `physics_data/data/` | 36 reference arrays, 1,188 trajectories, 252 plans, 40 transfer references |
| `physics_data/inputs/` | 60 noise-free initial packets and 24 pools plus sensor geometry |
| `audit_physics/` | Summary, numerical refinement by system and single-query evidence checks |
| `physics_bridge/` | Optional 18-row transfer index and hashes of the two banks |

## Use a single plan

The following host-side snippet reads one predetermined core task. It also works after building only the data tree.

```python
import csv
from apb.dataset import Bank

bank = Bank()
with (bank.root / "plans.csv").open(encoding="utf-8-sig", newline="") as f:
    plan_id = next(
        row["plan_id"] for row in csv.DictReader(f)
        if row["tier"] == "core" and row["subset"] == "fixed"
    )
plan = bank.plan(plan_id)
session, label = bank.open_plan(plan_id)
assert label is None
assert session.initial()["u"].shape == (101, 256)
```

Filter by tier, subset, split, phase and noise before making comparisons. A plan row may contain several budget checkpoints. The core evaluation specifies 180 fixed and 90 active rows per compatible method, including two noise levels. Extended evaluation includes the corresponding core conditions. Exclude development and validation rows from target scores.

| Field | Interpretation |
|---|---|
| `physics_id` / `trajectory_id` | Physical system and individual preparation |
| `observation_id` | Initial measurement condition. Hash the issued arrays separately for a precise audit. |
| `matched_item_id` / `cluster_id` | Matching key and group of correlated physical conditions |
| `trajectory_seed` | Generator root that can exceed 64 bits. Read as a Python integer, preserving the original digits. |
| `observation_seed`, `sensor_seed`, `pool_seed` | Independent controls for measurement noise, aperture position and action order |
| `sampling_seed`, `algorithm_seed` | Seeds to pass to the policy and discovery method in the host runner |

The [configuration](../apb/config.json) fixes the physical parameters, so `parameter_seed` is empty. In the extended panel, clean repeats change the algorithm seed. Noisy repeats change the observation draw. Use the per-factor panels to vary the aperture, pool, sampling strategy or algorithm individually. A new seed can still select a previously seen aperture.

## Regenerate the figures

The optional [plotting dependencies](../requirements-figures.txt) are only needed to regenerate the images. The renderer writes seven PNG files under `figures/` and uses development examples or independent illustration seeds. It can run before any bank is built.

```bash
python -m pip install -r requirements-figures.txt
python -m scripts.render_figures
```

| Figure | Input |
|---|---|
| [Nine fields](../figures/equations.png) | Ordinary start 0, P1, per-panel color ranges |
| [Two diffusion laws](../figures/ambiguity.png) | P1 starts 4 and 0, final time |
| [Active placement](../figures/placement.png) | P1 wave pair, aperture offset 16, 1% separation scale |
| [Feedback](../figures/feedback.png) | Spatial RMS of the first sequential configuration |
| [Initial-condition shift](../figures/initial_conditions.png) | Independent four-mode illustration, seed 19352 |
| [Operator expansion](../figures/expansion.png) | P1, first weak start and one translated probe per mechanism, with paired controls |
| [2D physics](../figures/physics.png) | P1, common first ordinary field, four final fields and signed changes |
