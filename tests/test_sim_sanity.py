import numpy as np
import pandas as pd
from handover.config import DT, T_TRIAL, FEATURES
from handover.sim.optical import optical_gain
from handover.sim.generator import make_trial
from handover.features.build import add_features
from handover.features.labels import add_labels


def test_gain_is_one_under_the_led_and_falls_with_offset():
    r = np.array([0.0, 0.3, 0.6, 1.0])
    g = optical_gain(r)
    assert abs(g[0] - 1.0) < 1e-9
    assert np.all(np.diff(g) < 0)


def test_trial_is_reproducible_and_has_the_expected_length():
    a, b = make_trial(3), make_trial(3)
    assert len(a) == int(T_TRIAL / DT)
    assert a.equals(b)
    assert not a.equals(make_trial(4))


def test_features_never_use_truth_columns():
    for bad in ("true_opt", "r", "blocked", "y", "usable"):
        assert bad not in FEATURES


def test_pipeline_produces_both_classes():
    raw = pd.concat([make_trial(i) for i in range(5)], ignore_index=True)
    df = add_labels(add_features(raw))
    assert df["y"].isin([0, 1]).all() and df["usable"].isin([0, 1]).all()
    assert df["y"].sum() > 0                       # some failures are predicted
    assert (df.loc[df["usable"] == 0, "y"] == 0).all()   # already-failed samples are never targets


def test_v2_is_mostly_blockage_driven_and_keeps_the_receiver_in_coverage():
    import pytest
    from handover import config as C
    from handover.sim.generator import make_dataset
    if C.SIM_PRESET != "v2":
        pytest.skip("v2 only")
    df = make_dataset(30)
    assert (df["r"] > 1.0).mean() < 0.12            # rarely outside the coverage radius
    assert (df["wifi_true"] < C.WIFI_MIN).mean() > 0.01   # Wi-Fi fades exist
