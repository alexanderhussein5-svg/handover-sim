"""Outcome-based labels. y = 1 means: the link works now, but will fail within the horizon.
Labels use the TRUE future optical level, never a rule applied to the measured signal."""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from handover.config import THR, H, K


def failure_starts(below, k):
    """True at s if the link is below threshold for k consecutive samples starting at s."""
    out = np.zeros(len(below), dtype=bool)
    if len(below) >= k:
        out[:len(below) - k + 1] = sliding_window_view(below, k).all(axis=1)
    return out


def future_failure_labels(below, h=H, k=K):
    """y[t] = 1 if a failure (>= k samples below threshold) starts within samples t+1 .. t+h
    and the link is still usable at t. Samples that are already failed are labelled 0 (and excluded
    from training through the 'usable' mask)."""
    fs = failure_starts(np.asarray(below, dtype=bool), k)
    y = np.array([fs[t + 1:t + h + 1].any() for t in range(len(fs))])
    return y & ~np.asarray(below, dtype=bool)


def add_labels(df):
    parts = []
    for _, g in df.groupby("trial"):
        g = g.copy()
        below = (g["true_opt"] < THR).to_numpy()
        g["y"] = future_failure_labels(below).astype(int)
        g["usable"] = (~below).astype(int)
        parts.append(g)
    return pd.concat(parts, ignore_index=True)
