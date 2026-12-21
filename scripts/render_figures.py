"""Render the publication figures with Matplotlib and deterministic APB fields.

Run from the repository root with python -m scripts.render_figures.
Only development profiles or independent illustration seeds are used.
"""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch
from matplotlib.ticker import FuncFormatter

from apb.design import CFG, T, X, generate, sensor_indices, waveform
from apb.sequential import generate as feedback_data
from apb.shift_fields import MODES
from expansion.design_ext import generate as generate_expansion
from expansion.design_ext import prepare, world_set


OUT = Path(__file__).resolve().parents[1] / "figures"
INK, MUTED, GRID = "#142843", "#486078", "#dae4ed"
BLUE, GREEN, ORANGE, VIOLET = "#2f5cb3", "#007f78", "#b95616", "#7646ad"
OCEAN = LinearSegmentedColormap.from_list(
    "ocean", ["#101739", "#293679", "#265da2", "#1589ab", "#0aafaa", "#78d5ad", "#ffedaa"]
)
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.titleweight": "bold",
        "axes.titlesize": 12.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GRID,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.axisbelow": True,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "axes.titlepad": 9,
        "lines.solid_capstyle": "round",
        "mathtext.fontset": "dejavusans",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    }
)


def finish(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / (name + ".png"), dpi=180, metadata={"Software": "ActivePDEBench"})
    plt.close(fig)


def space_axis(ax):
    ax.set_xlim(0, 2 * np.pi)
    ax.set_xticks([0, np.pi, 2 * np.pi], ["0", r"$\pi$", r"$2\pi$"])


def heat(ax, u, lo, hi):
    dx = X[1] - X[0]
    dt = T[1] - T[0]
    ax.imshow(
        u,
        origin="lower",
        cmap=OCEAN,
        aspect="auto",
        interpolation="nearest",
        extent=(-dx / 2, 2 * np.pi - dx / 2, -dt / 2, 1 + dt / 2),
        vmin=lo,
        vmax=hi,
    )
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.tick_params(length=0, pad=5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    space_axis(ax)


def gallery():
    fields = {}
    for group in CFG["groups"]:
        for name, u in generate(group, 0).items():
            fields[name] = u[0].copy()
    labels = {
        "heat": "Heat",
        "hyperdiffusion": "Fourth-order diffusion",
        "advection": "Advection",
        "advdiff": "Advection–diffusion",
        "burgers": "Viscous Burgers",
        "linear_rd": "Linear reaction–diffusion",
        "fisher": "Fisher–KPP",
        "kdv": "Korteweg–de Vries",
        "ks": "Kuramoto–Sivashinsky",
    }
    fig, axes = plt.subplots(3, 3, figsize=(12, 7.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.065, right=0.976, top=0.92, bottom=0.155, hspace=0.38, wspace=0.095)
    for ax, (key, label) in zip(axes.flat, labels.items(), strict=True):
        u = fields[key]
        heat(ax, u, u.min(), u.max())
        ax.set_title(label, loc="left")
    axes[1, 0].set_ylabel("Time  $t$", labelpad=10)
    fig.text(0.065, 0.046, r"Space  $x$   ·   One period from 0 to $2\pi$", color=MUTED)
    fig.text(0.57, 0.046, "Field range per panel", ha="right", color=MUTED)
    cb = fig.add_axes([0.64, 0.047, 0.26, 0.018])
    cb.imshow(np.linspace(0, 1, 256)[None, :], cmap=OCEAN, aspect="auto")
    cb.axis("off")
    fig.text(0.632, 0.046, "min", ha="right", color=MUTED)
    fig.text(0.911, 0.046, "max", color=MUTED)
    finish(fig, "equations")


def ambiguity():
    data = generate("decay", 0)
    a, b = data["heat"], data["hyperdiffusion"]
    np.testing.assert_array_equal(a[4], b[4])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.15))
    fig.subplots_adjust(left=0.079, right=0.974, bottom=0.19, top=0.705, wspace=0.29)
    fig.text(0.078, 0.88, "The initial field changes what we can learn", size=18, weight="bold")
    for ax, slot, title in zip(axes, [4, 0], ["Single frequency", "Four frequencies"], strict=True):
        ax.set_title(title, loc="left")
        for values, c, style, label in [
            (a, BLUE, "-", "Heat"),
            (b, ORANGE, "--", "Fourth-order diffusion"),
        ]:
            ax.plot(X, values[slot, -1], linestyle=style, color=c, lw=2.4, label=label)
        ax.grid(color=GRID, lw=0.7)
        space_axis(ax)
        ax.set_xlabel("Space  $x$")
        ax.set_ylabel("Field at $t=1$")
    axes[1].legend(loc="upper left", frameon=False, fontsize=10.5)
    finish(fig, "ambiguity")


def placement():
    # Translate one wave at fixed measuring geometry. The position index below
    # is physical shift, independent of the shuffled action ID in a trial.
    waves = generate("wave", 0)
    a, b = waves["advection"], waves["kdv"]
    assert np.array_equal(a[4], b[4])
    sensors = sensor_indices(16)
    frames = CFG["window_frames"]
    sigma = 0.01 * a[8, 0].std()
    diff = (a[8:40] - b[8:40])[:, frames][:, :, sensors]
    distance = np.linalg.norm(diff, axis=(1, 2)) / sigma
    fig = plt.figure(figsize=(12, 6.55))
    fig.text(
        0.074, 0.933, "Which placement lets the sensor tell the waves apart?", size=18, weight="bold"
    )
    fig.text(
        0.074,
        0.88,
        "Advection and KdV give identical starting records. The new probe has 32 possible positions.",
        color=MUTED,
        size=12,
    )
    indices = [0, 16, 24]
    for col, idx in enumerate(indices):
        ax = fig.add_axes([0.075 + col * 0.314, 0.52, 0.275, 0.24])
        u = a[8 + idx]
        heat(ax, u, u.min(), u.max())
        xx, tt = np.meshgrid(X[sensors], T[frames])
        ax.scatter(xx, tt, marker="s", s=5, facecolors="none", edgecolors="white", linewidths=0.55)
        ax.set_title(rf"Shift  {idx} $\Delta$" if idx else "No shift", loc="left")
        if col == 0:
            ax.set_ylabel("Time  $t$")
        else:
            ax.tick_params(labelleft=False)
        ax.set_xlabel("Space  $x$")
    ax = fig.add_axes([0.075, 0.13, 0.903, 0.235])
    ax.grid(axis="y", color=GRID)
    colors = [GREEN if d >= CFG["evidence"]["joint_sigma"] else "#a2b5cb" for d in distance]
    ax.bar(np.arange(32), distance, color=colors, width=0.72)
    ax.axhline(2, ls="--", lw=1.5, color=ORANGE)
    ax.text(
        0.015,
        2.15,
        "Evidence threshold",
        color=ORANGE,
        transform=ax.get_yaxis_transform(),
        va="bottom",
    )
    ax.set_xlim(-0.8, 31.8)
    ax.set_ylim(0, 5.6)
    ax.set_xticks([0, 4, 8, 12, 16, 20, 24, 28, 31])
    ax.set_yticks([0, 2, 4])
    ax.set_ylabel("Separation")
    ax.set_xlabel(r"Spatial shift in steps of $\Delta=2\pi/32$")
    finish(fig, "placement")


def feedback():
    data = feedback_data(0)
    t = data["t"]
    rms = np.sqrt(np.mean(data["u"] ** 2, axis=-1))
    fig = plt.figure(figsize=(12, 6))
    fig.text(0.077, 0.918, "The first response determines the second probe", size=18, weight="bold")
    fig.text(
        0.077,
        0.856,
        "All four laws start with the same decay at $k=1$. Curves show the spatial RMS of the field.",
        color=MUTED,
        size=12,
    )

    def panel(rect, k, keys, labels, colors, title):
        ax = fig.add_axes(rect)
        ax.set(xlim=(0, 3.1), ylim=(0, 1.05), xticks=[0, 1, 2, 3], yticks=[0, 0.5, 1])
        ax.set_title(title, loc="left")
        ax.grid(color=GRID, lw=0.7)
        for j, label, c in zip(keys, labels, colors, strict=True):
            y = rms[j, 1 + 8 * (k - 1)]
            ax.plot(t, y, lw=2.8, color=c)
            tx = 0.88 if k == 4 else 1.85
            yy = np.interp(tx, t, y)
            adjust = -0.15 if label == "D" else 0.07
            ax.text(
                tx,
                yy + adjust,
                label,
                color=c,
                weight="bold",
                size=12,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=0.8),
            )
        return ax

    root = panel(
        [0.075, 0.26, 0.315, 0.405],
        2,
        [0, 2],
        ["A or B", "C or D"],
        [BLUE, ORANGE],
        r"Query 1   ·   $k=2$",
    )
    root.set_ylabel("Field RMS")
    root.set_xlabel("Time  $t$")
    panel(
        [0.636, 0.525, 0.333, 0.234],
        4,
        [2, 3],
        ["C", "D"],
        [ORANGE, VIOLET],
        r"If C or D   ·   query $k=4$",
    )
    branch = panel(
        [0.636, 0.125, 0.333, 0.234],
        3,
        [0, 1],
        ["A", "B"],
        [BLUE, GREEN],
        r"If A or B   ·   query $k=3$",
    )
    branch.set_xlabel("Time  $t$")
    for y, to_y, label, c in [(0.54, 0.65, "C or D", ORANGE), (0.39, 0.23, "A or B", BLUE)]:
        arrow = FancyArrowPatch(
            (0.41, y),
            (0.595, to_y),
            transform=fig.transFigure,
            color=c,
            lw=1.8,
            arrowstyle="-|>",
            mutation_scale=14,
            connectionstyle="arc3,rad=0",
        )
        fig.add_artist(arrow)
        fig.text(
            0.50,
            (y + to_y) / 2,
            label,
            ha="center",
            va="center",
            color=c,
            weight="bold",
            bbox=dict(facecolor="white", edgecolor="none", pad=4),
        )
    finish(fig, "feedback")


def shift():
    # A fresh illustrative pair with the same amplitudes/phases before
    # normalization. These are not any method's held-out observations.
    bands = ((1, 2, 3, 4), MODES)
    fig, axs = plt.subplots(2, 2, figsize=(12, 5.3), gridspec_kw={"width_ratios": [1.75, 1]})
    fig.subplots_adjust(left=0.078, right=0.974, top=0.80, bottom=0.145, wspace=0.21, hspace=0.29)
    fig.text(0.078, 0.908, "Initial field", size=16, weight="bold")
    fig.text(0.68, 0.908, "Fourier amplitude", size=16, weight="bold")
    for i, (band, c, label) in enumerate(
        zip(bands, [BLUE, GREEN], ["Standard", "Shifted"], strict=True)
    ):
        u = waveform(X, band, np.random.default_rng(19352))
        left, right = axs[i]
        left.plot(X, u, color=c, lw=2.3)
        left.set_yticks([-1, 0, 1])
        left.axhline(0, color=GRID, zorder=0)
        left.set_ylim(-1.12, 1.12)
        space_axis(left)
        left.set_ylabel(label, color=c, weight="bold")
        magnitudes = 2 * np.abs(np.fft.rfft(u, norm="forward"))[1:9]
        right.bar(np.arange(1, 9), magnitudes, width=0.55, color=c)
        right.set(xticks=range(1, 9), ylim=(0, 0.5), yticks=[0, 0.25, 0.5])
        right.grid(axis="y", color=GRID)
        right.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        if i == 0:
            for ax in (left, right):
                ax.tick_params(labelbottom=False)
    axs[-1, 0].set_xlabel("Space  $x$")
    axs[-1, 1].set_xlabel("Wavenumber  $k$")
    finish(fig, "initial_conditions")


def expansion():
    """Compare simpler laws and the corresponding extensions on the same input."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.3), sharex=True)
    fig.subplots_adjust(top=0.749, bottom=0.123, left=0.081, right=0.977, wspace=0.32, hspace=0.52)
    fig.text(
        0.081, 0.92, "When can a simpler equation explain the same data?", size=17.5, weight="bold"
    )
    fig.text(0.081, 0.849, "Final field at $t=1$", size=11.5, color=MUTED)
    pairs = [
        ("E01", "Nonlinear diffusion", "Heat", 0.28, 1e5, r"$(u-0.28)\,10^5$"),
        ("E02", "Saturating reaction", "Quadratic", 0.0, 1e6, r"$u\,10^6$"),
        ("E03", "Sinusoidal reaction", "Linear", 0.0, 1e3, r"$u\,10^3$"),
    ]
    for col, (group, label, control, base, scale, unit) in enumerate(pairs):
        initial = prepare(group, 0)
        # Same physical translation under both laws, chosen solely by the
        # public initial peak location. Display the full noiseless reference.
        shift = int(np.argmin(np.abs(initial[4:36].argmax(axis=1) - len(X) // 2)))
        traces = []
        for law, params, _ in world_set(group, 0)[:2]:
            values = generate_expansion(initial, law, params)
            traces.append(values[[2, 4 + shift], -1])
        top, bottom = axes[:, col]
        top.set_title(f"{group}   {label}", loc="left", fontsize=11.7, pad=12)
        bottom.set_title(f"{control} control", loc="left", fontsize=11.2, color=MUTED)
        for ax in (top, bottom):
            space_axis(ax)
            ax.grid(color=GRID, linewidth=0.65)
        for (weak, strong), color, style, name in zip(
            traces, [BLUE, ORANGE], ["-", "--"], ["Expanded law", "Matched control"], strict=True
        ):
            top.plot(X, (weak - base) * scale, style, color=color, lw=2.3, label=name)
            bottom.plot(X, strong, style, color=color, lw=2.3)
        top.set_ylabel(unit)
        bottom.set_ylabel("$u$")
        bottom.set_xlabel("Space  $x$")
    fig.text(0.282, 0.849, "Weak start above, stronger probe below", color=MUTED, size=11.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        ncol=2,
        loc="center right",
        columnspacing=1.3,
        bbox_to_anchor=(0.99, 0.862),
        fontsize=10.7,
    )
    finish(fig, "expansion")


if __name__ == "__main__":
    from scripts.render_physics import render as render_physics

    gallery()
    ambiguity()
    placement()
    feedback()
    shift()
    expansion()
    render_physics()
