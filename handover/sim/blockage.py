import numpy as np
from handover import config as C
from handover.config import DT


def _duration(rng):
    if C.BLOCK_DUR[0] == "uniform":
        return rng.uniform(C.BLOCK_DUR[1], C.BLOCK_DUR[2])
    _, median, sigma, lo, hi = C.BLOCK_DUR
    return float(np.clip(rng.lognormal(np.log(median), sigma), lo, hi))


def _depth(rng):
    mix = C.BLOCK_MIX
    if len(mix) == 1:
        return rng.uniform(*mix[0][1])
    u, acc = rng.random(), 0.0
    for p, (lo, hi) in mix:
        acc += p
        if u <= acc:
            return rng.uniform(lo, hi)
    return rng.uniform(*mix[-1][1])


def blockage(n, rng, mean_gap_s=C.BLOCK_MEAN_GAP_S):
    """Multiplicative shadow factor g(t) in [0, 1]. Blockages arrive randomly, fall in over a few samples
    (sudden or slow), last a random time, then clear the same way. Some are deep, some only partial."""
    g = np.ones(n)
    t = 0
    while True:
        t += int(rng.exponential(mean_gap_s / DT))
        dur = int(_duration(rng) / DT)
        depth = _depth(rng)
        ramp = int(rng.integers(*C.BLOCK_RAMP))
        dur = max(dur, ramp + 1)
        if t + dur + ramp >= n:
            break
        g[t:t + ramp] = np.linspace(1, depth, ramp)
        g[t + ramp:t + dur] = depth
        g[t + dur:t + dur + ramp] = np.linspace(depth, 1, ramp)
        t += dur + ramp
    return g
