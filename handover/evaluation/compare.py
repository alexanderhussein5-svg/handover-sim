"""Run strategies on identical trials; tune the ML threshold on TRAINING trials only."""
import itertools
import numpy as np
import pandas as pd
from handover import config as C
from handover.evaluation.metrics import trial_counts, aggregate
from handover.strategies import make_strategy


def trials_from_df(df, model=None):
    """List of per-trial arrays. If a model is given, attach its failure probability."""
    prob_all = None
    if model is not None:
        prob_all = np.zeros(len(df))
        ok = ~df[C.FEATURES].isna().any(axis=1).to_numpy()
        prob_all[ok] = model.predict_proba(df.loc[ok, C.FEATURES])[:, 1]
    out = []
    for tid, g in df.groupby("trial"):
        idx = g.index.to_numpy()
        out.append({"trial": int(tid), "true_opt": g["true_opt"].to_numpy(), "opt": g["opt"].to_numpy(),
                    "wifi": g["wifi"].to_numpy(),
                    "wifi_true": g["wifi_true"].to_numpy() if "wifi_true" in g else None, "prob": prob_all[df.index.get_indexer(idx)] if prob_all is not None else None})
    return out


def run_strategy(strategy, trial):
    strategy.reset()
    prob = trial["prob"]
    want = np.zeros(len(trial["opt"]), dtype=bool)
    for i in range(len(want)):
        want[i] = strategy.step(trial["opt"][i], trial["wifi"][i], prob[i] if prob is not None else None)
    return want


def evaluate(name, trials, **params):
    per = [trial_counts(t["true_opt"], run_strategy(make_strategy(name, **params), t), t.get("wifi_true")) for t in trials]
    return aggregate(per)


def ml_curve(trials, grid=C.THRESHOLD_GRID, **params):
    rows = []
    for p in grid:
        m = evaluate("C_ml", trials, p_on=p, **params)
        m["threshold"] = p
        rows.append(m)
    return pd.DataFrame(rows)


def expand(**axes):
    """expand(hold=[1, 2], back_hold=[5, 10]) -> list of parameter dicts (every combination)."""
    return [dict(zip(axes, vals)) for vals in itertools.product(*axes.values())]


def _key(m):
    return (m["outage_s_per_hour"], m["switches_per_hour"])         # lowest outage, then fewest switches


def tune(name, trials, grid):
    """Best parameters for a strategy on the given (TRAINING) trials."""
    best, best_key = None, None
    for params in grid:
        k = _key(evaluate(name, trials, **params))
        if best_key is None or k < best_key:
            best, best_key = params, k
    return best


def pick_threshold(curve_train):
    """ML alarm threshold with the lowest outage on TRAINING trials (same rule used to tune A and B)."""
    row = curve_train.assign(_o=curve_train["outage_s_per_hour"], _s=curve_train["switches_per_hour"]).sort_values(["_o", "_s"]).iloc[0]
    return float(row["threshold"])
