"""Static full-pool orderings. No acquired trajectories enter these rules."""

import numpy as np


NAMES = (
    "uniform_random",
    "max_std",
    "broadband",
    "spectral_outlier",
    "space_filling",
    "sensor_energy",
)


def _real_array(values, label):
    array = np.asarray(values)
    if array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        raise ValueError(f"{label} must contain finite real numbers")
    return array.astype(np.float64, copy=False)


def _rounded(values):
    """Keep round-off from breaking physically equal scores."""
    scale = np.max(np.abs(values))
    if scale == 0:
        return values
    return np.round(values / scale, 12)


def _midranks(values):
    values = _rounded(values)
    left = values[:, None]
    return (left > values).sum(axis=1) + 0.5 * (left == values).sum(axis=1)


def _entropy(amplitude):
    power = amplitude**2
    # Account for the conjugate of every positive bin except Nyquist.
    power[:, :-1] *= 2
    totals = power.sum(axis=1, keepdims=True)
    probabilities = np.divide(power, totals, out=np.zeros_like(power), where=totals > 0)
    logs = np.log(probabilities, out=np.zeros_like(power), where=probabilities > 0)
    return -(probabilities * logs).sum(axis=1)


def _sensor_indices(x, sensor_x):
    grid = _real_array(x, "x")
    sensors = _real_array(sensor_x, "sensor_x")
    if grid.shape != (256,) or not np.all(np.diff(grid) > 0):
        raise ValueError("x must contain 256 increasing grid coordinates")
    if sensors.ndim != 1 or not sensors.size:
        raise ValueError("sensor_x must be a nonempty coordinate vector")
    tolerance = min(np.min(np.diff(grid)) / 4, 1e-7 * max(1, np.max(np.abs(grid))))
    period = 2 * np.pi
    if np.allclose(grid, np.arange(256) * (period / 256), rtol=0, atol=tolerance):
        # A window crossing x=0 may use a continuous, unwrapped coordinate axis.
        delta = np.abs(grid[:, None] - np.remainder(sensors, period))
        distances = np.minimum(delta, period - delta)
    else:
        distances = np.abs(grid[:, None] - sensors)
    indices = np.argmin(distances, axis=0)
    if np.max(np.min(distances, axis=0)) > tolerance:
        raise ValueError("sensor_x must lie on the grid x")
    if np.unique(indices).size != sensors.size:
        raise ValueError("duplicated sensor coordinate")
    return indices


def project_to_sensors(field, x, sensor_x):
    """Project a full forward solution onto sensors, preserving order and leading axes."""
    values = np.asarray(field)
    if values.ndim == 0 or values.shape[-1] != 256:
        raise ValueError("field must have a final spatial axis of length 256")
    return np.take(values, _sensor_indices(x, sensor_x), axis=-1)


def _space_filling(pool, priority):
    center = pool.mean(axis=0)
    distances = np.linalg.norm(pool - center, axis=1)
    order = []
    while priority.size:
        chosen = priority[np.argmax(_rounded(distances[priority]))]
        order.append(int(chosen))
        priority = priority[priority != chosen]
        new_distances = np.linalg.norm(pool - pool[chosen], axis=1)
        distances = new_distances if len(order) == 1 else np.minimum(distances, new_distances)
    return order


def plan(name, pool, seed, *, x=None, sensor_x=None):
    """Precommit a permutation of 32 action indices from public information."""
    if name not in NAMES:
        raise ValueError(f"unknown static control: {name}")
    fields = _real_array(pool, "pool")
    if fields.shape != (32, 256):
        raise ValueError("pool must be shaped (32, 256)")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    priority = np.random.Generator(np.random.PCG64(int(seed))).permutation(32)
    if name == "uniform_random":
        return priority.tolist()

    # A common scale preserves relative amplitudes, distances and physical units of comparison.
    scale = np.max(np.abs(fields))
    if scale > 0:
        fields = fields / scale
    if name == "space_filling":
        return _space_filling(fields, priority)
    deviations = fields - fields[:, :1]
    deviations -= deviations.mean(axis=1, keepdims=True)
    spread = np.sqrt(np.mean(deviations**2, axis=1))
    if name == "max_std":
        scores = spread
    elif name == "sensor_energy":
        scores = np.sum(project_to_sensors(deviations, x, sensor_x) ** 2, axis=1)
    else:
        amplitude = np.abs(np.fft.rfft(deviations, axis=1)[:, 1:])
        amplitude[amplitude < 1e-12 * amplitude.max(axis=1, keepdims=True)] = 0
        if name == "broadband":
            scores = _midranks(spread) + _midranks(_entropy(amplitude))
        else:
            median = np.median(amplitude, axis=0)
            scores = np.linalg.norm(amplitude - median, axis=1)
            scores[scores < 1e-12 * amplitude.max()] = 0
    return priority[np.argsort(-_rounded(scores)[priority], kind="stable")].tolist()
