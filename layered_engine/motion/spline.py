"""Continuous splines for joint channels (task TASK-024). Spec: wiki decisions/splines-not-smoothstep.

A channel is a list of keys {"f", "v"} (+ "t", the slope per frame, for cubic-bezier/explicit tangents). Between keys
the curve is a cubic Hermite spline whose tangent at a key is shared by the segment before and after it, so velocity is
continuous across every key: there is no per-segment easing and no stop at a key. For Catmull-Rom the tangent at a key
is the slope between its neighbours (the standard non-uniform form); the two end keys use the one-sided slope.
`hold_frames` are the one deliberate exception: inside a hold the value stays at its starting value.
"""

from __future__ import annotations

import numpy as np


def tangents(keys: list[dict], interpolation: str = "catmull-rom") -> np.ndarray:
    f = np.array([k["f"] for k in keys], dtype=np.float64)
    v = np.array([k["v"] for k in keys], dtype=np.float64)
    if interpolation == "cubic-bezier":
        return np.array([k["t"] for k in keys], dtype=np.float64)
    n = len(keys)
    if n < 2:
        return np.zeros(n)
    m = np.empty(n)
    m[0] = (v[1] - v[0]) / (f[1] - f[0])
    m[-1] = (v[-1] - v[-2]) / (f[-1] - f[-2])
    if n > 2:
        m[1:-1] = (v[2:] - v[:-2]) / (f[2:] - f[:-2])
    return m


def evaluate(keys: list[dict], frames, interpolation: str = "catmull-rom", hold_frames=()) -> np.ndarray:
    """Channel values at `frames` (outside the key range the end value is held)."""
    frames = np.atleast_1d(np.asarray(frames, dtype=np.float64))
    f = np.array([k["f"] for k in keys], dtype=np.float64)
    v = np.array([k["v"] for k in keys], dtype=np.float64)
    if len(keys) == 1:
        return np.full(frames.shape, v[0])
    m = tangents(keys, interpolation)
    at = np.clip(frames, f[0], f[-1])
    for a, b in hold_frames:
        held = (frames >= a) & (frames <= b)
        at = np.where(held, a, at)
    i = np.clip(np.searchsorted(f, at, side="right") - 1, 0, len(f) - 2)
    h = f[i + 1] - f[i]
    s = (at - f[i]) / h
    s2, s3 = s * s, s * s * s
    return ((2 * s3 - 3 * s2 + 1) * v[i] + (s3 - 2 * s2 + s) * h * m[i]
            + (-2 * s3 + 3 * s2) * v[i + 1] + (s3 - s2) * h * m[i + 1])


def fit(values: np.ndarray, tolerance: float = 0.75, max_keys: int | None = None) -> list[int]:
    """Frames to key so the Catmull-Rom curve stays within `tolerance` of `values` at every frame.

    Greedy: start with the two ends and add a key at the worst frame until the fit is good enough. Deterministic.
    """
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    if n <= 2:
        return list(range(n))
    keys = [0, n - 1]
    frames = np.arange(n)
    limit = max_keys or n
    while len(keys) < limit:
        curve = evaluate([{"f": k, "v": values[k]} for k in keys], frames)
        err = np.abs(curve - values)
        err[keys] = 0.0
        worst = int(np.argmax(err))
        if err[worst] <= tolerance:
            break
        keys = sorted(keys + [worst])
    return keys


def max_velocity_jump(keys: list[dict], interpolation: str = "catmull-rom", eps: float = 1e-4) -> float:
    """Largest difference between the velocity just before and just after an interior key (0 for a C1 curve)."""
    worst = 0.0
    for k in keys[1:-1]:
        f = k["f"]
        before = (evaluate(keys, f, interpolation) - evaluate(keys, f - eps, interpolation)) / eps
        after = (evaluate(keys, f + eps, interpolation) - evaluate(keys, f, interpolation)) / eps
        worst = max(worst, float(abs(after - before)[0]))
    return worst
