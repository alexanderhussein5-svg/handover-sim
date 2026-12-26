"""Raw trial generation. Truth columns (true_opt, wifi_true, r, blocked) exist for labelling, evaluation and
plots only; they are never features."""
import numpy as np
import pandas as pd
from handover import config as C
from handover.config import DT, T_TRIAL, N_TRIALS, SEED
from handover.sim.optical import optical_gain, ambient, sense, tilt_process
from handover.sim.wifi import rssi
from handover.sim.mobility import trajectory
from handover.sim.blockage import blockage


def make_trial(trial_id, seed=SEED):
    """One reproducible trial: the same (trial_id, seed, preset) always gives the same data."""
    rng = np.random.default_rng([seed, trial_id])
    n = int(T_TRIAL / DT)
    r = trajectory(n, rng)
    g = blockage(n, rng)
    tilt = tilt_process(n, rng, C.TILT_STD_DEG, C.TILT_CORR) if C.TILT_STD_DEG > 0 else 0.0
    true_opt = optical_gain(r, tilt=tilt) * g
    opt, amb = sense(true_opt, ambient(n, rng), rng)
    wifi_true, wifi = rssi(r, rng)
    return pd.DataFrame({
        "trial": trial_id, "t": np.arange(n),
        "r": r, "blocked": (g < 0.9).astype(int), "true_opt": true_opt, "wifi_true": wifi_true,   # truth (never features)
        "opt": opt, "amb": amb, "wifi": wifi,                                                       # what the receiver sees
    })


def make_dataset(n_trials=N_TRIALS, seed=SEED):
    return pd.concat([make_trial(i, seed) for i in range(n_trials)], ignore_index=True)
