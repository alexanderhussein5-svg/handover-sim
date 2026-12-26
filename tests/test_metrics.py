import numpy as np
from handover import config as C
from handover.evaluation.metrics import failure_events, trial_counts, aggregate


def trace(n=200, fail=(20, 30)):
    x = np.ones(n)
    x[fail[0]:fail[1]] = 0.0
    return x


def test_failure_events_ignore_short_dips():
    x = np.ones(50); x[10] = 0.0; x[20:25] = 0.0
    assert failure_events(x, k=2) == [(20, 25)]


def test_early_switch_has_positive_lead_and_only_the_switching_outage():
    want = np.zeros(200, dtype=bool); want[15:40] = True          # switch 5 samples before the failure
    c = trial_counts(trace(), want)
    assert (c["early"], c["late"], c["missed"]) == (1, 0, 0)
    assert abs(c["lead_sum_s"] - 5 * C.DT) < 1e-9
    assert c["outage_samples"] == 4                               # 2 switching samples out, 2 back
    assert c["false_alarms"] == 0


def test_late_and_missed_failures():
    late = np.zeros(200, dtype=bool); late[24:40] = True
    assert trial_counts(trace(), late)["late"] == 1
    assert trial_counts(trace(), np.zeros(200, dtype=bool))["missed"] == 1


def test_false_alarm_is_counted_but_a_clean_return_is_not_ping_pong():
    want = np.zeros(200, dtype=bool); want[100:106] = True
    c = trial_counts(np.ones(200), want)
    assert c["false_alarms"] == 1 and c["ping_pong"] == 0


def test_premature_return_is_ping_pong():
    want = np.zeros(200, dtype=bool); want[100:106] = True; want[110:120] = True    # back to optical, then Wi-Fi again 4 samples later
    c = trial_counts(np.ones(200), want)
    assert c["ping_pong"] == 1


def test_still_on_wifi_from_an_earlier_event_is_carried_not_early():
    x = np.ones(300); x[20:30] = 0.0; x[60:70] = 0.0
    want = np.zeros(300, dtype=bool); want[15:80] = True                           # one long Wi-Fi run covers both failures
    c = trial_counts(x, want)
    assert (c["early"], c["carried"]) == (1, 1)


def test_aggregate_normalises_per_hour():
    c = trial_counts(trace(n=36000), np.zeros(36000, dtype=bool))     # exactly 1 hour at DT = 0.1
    a = aggregate([c])
    assert abs(a["hours"] - 1.0) < 1e-9 and a["missed_rate"] == 1.0


def test_wifi_in_a_fade_counts_as_outage_when_the_system_sits_on_it():
    want = np.zeros(200, dtype=bool); want[50:100] = True
    wifi_true = np.full(200, -50.0); wifi_true[60:80] = -90.0               # Wi-Fi fade while on Wi-Fi
    c = trial_counts(np.ones(200), want, wifi_true)
    assert c["outage_samples"] == 4 + 20                                    # 2 switching samples each way + 20 fade samples
