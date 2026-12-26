"""Windowed features, computed per trial so nothing leaks across trial boundaries."""
import numpy as np
import pandas as pd
from handover.config import N_WIN


def _trial_features(df):
    out = df.copy()
    o = out["opt"]
    roll = o.rolling(N_WIN)
    out["opt_mean"], out["opt_std"] = roll.mean(), roll.std()
    out["opt_min"], out["opt_max"] = roll.min(), roll.max()
    w = np.arange(N_WIN) - (N_WIN - 1) / 2          # least-squares slope over the window
    w = w / (w ** 2).sum()
    out["opt_slope"] = np.convolve(o.to_numpy(), w[::-1])[:len(o)]
    out.iloc[:N_WIN - 1, out.columns.get_loc("opt_slope")] = np.nan
    out["sar"] = o / (out["amb"] + 1e-3)             # signal-to-ambient ratio
    out["wifi_mean"] = out["wifi"].rolling(N_WIN).mean()
    return out


def add_features(df):
    return pd.concat([_trial_features(g) for _, g in df.groupby("trial")], ignore_index=True)
