import numpy as np
from handover import config as C
from handover.config import DT


def _walk(n, rng, r_max):
    """v1: a smooth random walk that bounces between 0 and r_max."""
    r = np.empty(n)
    r[0] = rng.uniform(0, 0.8)
    v = 0.0
    for i in range(1, n):
        v = 0.97 * v + rng.normal(0, 0.03)
        r[i] = r[i - 1] + v * DT * C.SPEED_SCALE
        if r[i] < 0 or r[i] > r_max:
            v = -v
            r[i] = np.clip(r[i], 0, r_max)
    return r


def _ou(n, rng):
    """v2: a damped, noisy spring pulling the receiver back toward the middle of the cell, so it mostly
    stays in coverage and only occasionally wanders to the edge. Reflected at r = 0."""
    r = np.empty(n)
    r[0] = abs(rng.normal(C.MOB_CENTER, 0.25))
    v = 0.0
    s = C.MOB_NOISE * np.sqrt(DT)
    for i in range(1, n):
        v += (-C.MOB_DAMP * v - C.MOB_STIFF * (r[i - 1] - C.MOB_CENTER)) * DT + s * rng.normal()
        r[i] = r[i - 1] + v * DT
        if r[i] < 0:
            r[i], v = -r[i], -v
    return np.clip(r, 0, C.R_MAX + 0.5)


def trajectory(n, rng, r_max=C.R_MAX):
    return _ou(n, rng) if C.MOBILITY == "ou" else _walk(n, rng, r_max)
