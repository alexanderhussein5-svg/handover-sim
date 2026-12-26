import numpy as np
from handover.config import SENSOR_NOISE, SHOT_NOISE


def optical_gain(r, h=1.0, m=1, tilt=0.0):
    """Lambertian line-of-sight gain, normalised to 1.0 directly under the LED with a level receiver.
    r: horizontal offset from the LED axis (m); h: height (m); m: Lambertian order;
    tilt: receiver tilt in radians (0 = facing straight up). Gain ~ cos^m(phi) * cos(psi) / d^2 with
    phi = angle at the LED and psi = incidence angle at the receiver = phi + tilt (clipped at 90 degrees)."""
    d2 = h * h + r * r
    if np.isscalar(tilt) and tilt == 0.0:                        # level receiver: the original closed form
        return ((h * h / d2) ** ((m + 1) / 2)) / d2 * h * h
    cos_phi = h / np.sqrt(d2)
    psi = np.arccos(np.clip(cos_phi, -1, 1)) + tilt
    return (cos_phi ** m) * np.clip(np.cos(psi), 0, None) / d2 * h * h


def tilt_process(n, rng, std_deg, corr):
    """Slowly varying receiver tilt (hand-held device), in radians."""
    out = np.zeros(n)
    innov = np.deg2rad(std_deg) * np.sqrt(1 - corr ** 2)
    for i in range(1, n):
        out[i] = corr * out[i - 1] + rng.normal(0, innov)
    return out


def ambient(n, rng):
    """Slowly drifting room light."""
    return np.clip(0.3 + np.cumsum(rng.normal(0, 0.003, n)), 0, None)


def sense(true_opt, amb_true, rng, noise=SENSOR_NOISE):
    """Photodiode with LED-on / LED-off differential sampling.
    Returns (optical estimate = on - off, ambient estimate = off). Optional signal-dependent shot noise."""
    n = len(true_opt)
    on = true_opt + amb_true + rng.normal(0, noise, n)
    off = amb_true + rng.normal(0, noise, n)
    if SHOT_NOISE > 0:
        on = on + rng.normal(0, 1, n) * SHOT_NOISE * np.sqrt(np.clip(true_opt, 0, None))
    return on - off, off
