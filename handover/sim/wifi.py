import numpy as np
from handover import config as C
from handover.config import DT


def _fades(n, rng):
    """Independent Wi-Fi fades (dB of extra loss): random onset, 1-4 s long, 15-30 dB deep, short ramps."""
    f = np.zeros(n)
    if C.WIFI_FADE_GAP_S is None:
        return f
    t = 0
    while True:
        t += int(rng.exponential(C.WIFI_FADE_GAP_S / DT))
        dur = int(rng.uniform(*C.WIFI_FADE_DUR_S) / DT)
        depth = rng.uniform(*C.WIFI_FADE_DEPTH_DB)
        if t + dur + 3 >= n:
            break
        f[t:t + 3] = np.linspace(0, depth, 3)
        f[t + 3:t + dur] = depth
        f[t + dur:t + dur + 3] = np.linspace(depth, 0, 3)
        t += dur + 3
    return f


def rssi(r, rng, ap_distance=C.AP_DISTANCE):
    """Wi-Fi RSSI (dBm): log-distance path loss + correlated shadowing (+ independent fades in v2).
    Returns (true_rssi, measured_rssi); the measurement adds 1 dB of noise."""
    n = len(r)
    shadow = np.zeros(n)
    for i in range(1, n):
        shadow[i] = 0.95 * shadow[i - 1] + rng.normal(0, C.WIFI_SHADOW_STD)
    true = -35 - 25 * np.log10(ap_distance + C.WIFI_R_COUPLING * r) + shadow
    if C.WIFI_FADE_GAP_S is not None:
        true = true - _fades(n, rng)
    return true, true + rng.normal(0, 1.0, n)
