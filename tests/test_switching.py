import numpy as np
from handover.evaluation.switching import link_timeline


def test_switch_costs_delay_samples_in_both_directions():
    want = np.array([0, 0, 1, 1, 1, 1, 0, 0, 0, 0], dtype=bool)
    link, decisions = link_timeline(want, delay=2)
    assert link.tolist() == [0, 0, 2, 2, 1, 1, 2, 2, 0, 0]
    assert decisions == [(2, 1), (6, 0)]


def test_zero_delay_switch_is_instant():
    link, _ = link_timeline(np.array([0, 1, 1, 0], dtype=bool), delay=0)
    assert link.tolist() == [0, 1, 1, 0]
