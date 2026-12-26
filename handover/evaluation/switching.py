"""The same switching model for every strategy, so differences come from the decision logic only."""
import numpy as np
from handover.config import SW_DELAY


def link_timeline(want_wifi, delay=SW_DELAY):
    """Turn the strategy's wishes into the real link state.
    link: 0 = optical, 1 = Wi-Fi, 2 = switching (no traffic for `delay` samples).
    Returns (link, decisions) where decisions = [(sample, target_link), ...]."""
    n = len(want_wifi)
    link = np.zeros(n, dtype=int)
    cur, target, timer, decisions = 0, 0, 0, []
    for i in range(n):
        if timer == 0 and bool(want_wifi[i]) != (cur == 1):
            target = int(bool(want_wifi[i]))
            decisions.append((i, target))
            if delay == 0:
                cur = target
            else:
                timer = delay
        if timer > 0:
            link[i] = 2
            timer -= 1
            if timer == 0:
                cur = target
        else:
            link[i] = cur
    return link, decisions
