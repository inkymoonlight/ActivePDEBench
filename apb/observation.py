"""Public residual for a simulated full-period field, using only purchased observations."""

import numpy as np

from .controls import project_to_sensors


def forward_residual(x, t, predicted, observation):
    """Return prediction minus observation in the actual time and aperture order.

    predicted must be a full-domain forward solution from the selected initial
    field. Include all observation times in t; extra solver times are permitted.
    """
    times = np.asarray(t, dtype=float)
    target = np.asarray(observation["t"], dtype=float)
    for axis in (times, target):
        if (
            axis.ndim != 1
            or not axis.size
            or not np.isfinite(axis).all()
            or (np.diff(axis) <= 0).any()
        ):
            raise ValueError("Expected increasing finite times")
    values = np.asarray(predicted)
    measured = np.asarray(observation["u"])
    for arr in (values, measured):
        if arr.dtype.kind not in "fiu" or not np.isfinite(arr).all():
            raise ValueError("Expected a real finite field")
    if values.shape != (times.size, 256) or measured.shape != (target.size, len(observation["x"])):
        raise ValueError("Check the time-first field layout and full spatial grid")

    rows = np.searchsorted(times, target).clip(max=times.size - 1)
    previous = np.maximum(rows - 1, 0)
    rows = np.where(abs(times[rows] - target) < abs(times[previous] - target), rows, previous)
    if np.unique(rows).size != target.size or not np.allclose(
        times[rows], target, rtol=1e-7, atol=1e-10
    ):
        raise ValueError("Forward solution must include the sensor times")
    projected = project_to_sensors(values[rows], x, observation["x"])
    return projected.astype(float) - measured
