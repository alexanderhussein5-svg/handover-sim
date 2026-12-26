import numpy as np
from handover.features.labels import failure_starts, future_failure_labels


def test_failure_needs_k_consecutive_samples():
    below = np.array([0, 0, 1, 0, 0, 0], dtype=bool)          # a single-sample dip is not a failure
    assert not future_failure_labels(below, h=3, k=2).any()


def test_label_marks_samples_just_before_a_failure():
    below = np.array([0, 0, 0, 0, 1, 1, 1, 0, 0, 0], dtype=bool)   # failure starts at index 4
    y = future_failure_labels(below, h=3, k=2)
    assert not y[0]                       # failure is 4 samples away, horizon is 3
    assert y[1] and y[2] and y[3]         # failure starts within 3 samples
    assert not y[4:7].any()               # already failed: not a prediction target
    assert not y[7:].any()


def test_failure_starts_at_the_end_of_a_trial_is_safe():
    below = np.array([0, 0, 0, 1], dtype=bool)
    assert not failure_starts(below, 2).any()               # only 1 sample left, cannot be k=2
