"""Regenerate figures/physics.png from the four P1 development problems."""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np

from physics import two


OUT = Path(__file__).resolve().parents[1] / "figures" / "physics.png"
INK, MUTED, GRID = "#142843", "#486078", "#dae4ed"
STATE = LinearSegmentedColormap.from_list(
    "ocean", ["#101739", "#293679", "#265da2", "#1589ab", "#0aafaa", "#78d5ad", "#ffedaa"]
)
CHANGE = LinearSegmentedColormap.from_list(
    "difference", ["#162958", "#2552aa", "#448bdf", "#f7f9fd", "#ec913d", "#c34a1b", "#7a1730"]
)
LABELS = {
    "burgers2d": "Scalar Burgers",
    "ac2d": "Allen–Cahn",
    "adr2d": "ADR",
    "ns2d": "NS vorticity",
}
LIMIT = 0.8


def _fields():
    """Use the first ordinary preparation in P1. The NS field is vorticity."""
    initial = two.prepare("burgers2d", 0)[:1]
    outputs = {}
    for law, label in LABELS.items():
        np.testing.assert_array_equal(two.prepare(law, 0)[:1], initial)
        outputs[label] = two.solve(law, two.spec(law, 0), initial)[0, -1]
    return initial[0], outputs


def _panel(fig, left, bottom, values, cmap, *, axes=False):
    """Each coloured cell is one grid reading, with y increasing upwards."""
    if not np.isfinite(values).all() or np.max(np.abs(values)) > LIMIT:
        raise ValueError("Field outside the displayed range")
    size = 0.162
    ax = fig.add_axes([left, bottom, size, size * fig.get_figwidth() / fig.get_figheight()])
    dx = two.X[1] - two.X[0]
    dy = two.Y[1] - two.Y[0]
    # Repeat one column and row at the periodic seam for the axis endpoints.
    ax.imshow(
        np.pad(values, ((0, 1), (0, 1)), mode="wrap"),
        extent=(-dx / 2, 2 * np.pi + dx / 2, -dy / 2, 2 * np.pi + dy / 2),
        vmin=-LIMIT,
        vmax=LIMIT,
        cmap=cmap,
        origin="lower",
        interpolation="nearest",
    )
    ax.set(xlim=(0, 2 * np.pi), ylim=(0, 2 * np.pi))
    if axes:
        for ticks in (ax.set_xticks, ax.set_yticks):
            ticks([0, np.pi, 2 * np.pi], ["0", r"$\pi$", r"$2\pi$"])
        ax.tick_params(colors=MUTED, length=0, pad=4, labelsize=10)
        ax.set_xlabel("$x$", color=MUTED, labelpad=1)
        ax.set_ylabel("$y$", color=MUTED, labelpad=7, rotation=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    else:
        ax.axis("off")


def _key(fig, y, caption, cmap):
    left, width = 0.056, 0.162
    fig.text(left, y + 0.046, caption, weight="bold", size=11.2, color=INK)
    ax = fig.add_axes([left, y, width, 0.024])
    ax.imshow(np.linspace(-LIMIT, LIMIT, 256)[None, :], cmap=cmap, aspect="auto")
    ax.axis("off")
    for offset, tick, alignment in ((0, "−0.8", "left"), (0.5, "0", "center"), (1, "+0.8", "right")):
        fig.text(left + offset * width, y - 0.034, tick, color=MUTED, ha=alignment, size=10.5)


def figure():
    initial, outputs = _fields()
    fig = plt.figure(figsize=(12, 6.35), facecolor="white")
    fig.text(
        0.056, 0.92, "How four 2D equations evolve the same initial field", weight="bold", size=18
    )
    fig.text(
        0.056,
        0.857,
        r"Profile P1  ·  $64 \times 64$ periodic grid  ·  Fields at $t=1$ above and signed changes below",
        size=12,
        color=MUTED,
    )
    fig.add_artist(Line2D([0.243, 0.243], [0.067, 0.80], lw=1, color=GRID, transform=fig.transFigure))
    fig.text(0.056, 0.771, r"Input   $t=0$", size=12, weight="bold")
    _panel(fig, 0.056, 0.442, initial, STATE, axes=True)
    _key(fig, 0.265, r"Field   $u(t)$", STATE)
    _key(fig, 0.112, r"Change   $u(1)-u(0)$", CHANGE)
    for j, (label, final) in enumerate(outputs.items()):
        left = 0.27 + 0.181 * j
        delta = final - initial
        fig.text(left, 0.771, label, size=12, weight="bold")
        _panel(fig, left, 0.442, final, STATE)
        _panel(fig, left, 0.067, delta, CHANGE)
        rms = np.sqrt(np.mean(delta**2))
        fig.text(left, 0.391, f"RMS change   {rms:.3f}", size=10.5, color=MUTED)
    return fig


def render():
    """Use identical styling when run standalone or through scripts.render_figures."""
    OUT.parent.mkdir(exist_ok=True)
    with mpl.rc_context():
        mpl.rcdefaults()
        mpl.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
        fig = figure()
        fig.savefig(OUT, dpi=180, metadata={"Software": "ActivePDEBench"})
        plt.close(fig)


if __name__ == "__main__":
    render()
