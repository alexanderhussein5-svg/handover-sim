from handover.strategies import LossTriggered, EventTriggered, MLPredictor


def run(s, opts, wifis=None, probs=None):
    out = []
    for i, o in enumerate(opts):
        out.append(s.step(o, wifis[i] if wifis else -50.0, probs[i] if probs else None))
    return out


def test_loss_triggered_waits_for_loss_then_returns_with_hold():
    s = LossTriggered(thr=0.25, hold=3, back_level=0.35, back_hold=4)
    out = run(s, [1, 1, 0.1, 0.1, 0.1, 0.1] + [0.5] * 6)
    assert out[:4] == [False, False, False, False]      # needs 3 low samples
    assert out[4] is True                               # third low sample (index 4) triggers
    assert out[5:9] == [True, True, True, True] and out[9] is False   # returns after 4 recovered samples... then off


def test_event_triggered_needs_a_usable_wifi_neighbour():
    s = EventTriggered(t1=0.4, hys=0.05, t2=-65, hys_db=1, ttt=2, ttt_back=2)
    assert not any(run(s, [0.1] * 10, wifis=[-80.0] * 10))          # optical weak but Wi-Fi unusable: stay
    s.reset()
    assert any(run(s, [0.1] * 10, wifis=[-50.0] * 10))              # Wi-Fi fine: switch


def test_ml_predictor_switches_early_and_returns_only_when_safe():
    s = MLPredictor(p_on=0.5, p_off=0.2, hold=1, back_level=0.35, back_hold=2)
    out = run(s, [0.9] * 6, probs=[0.1, 0.2, 0.6, 0.6, 0.3, 0.1])   # optical still fine, model warns
    assert out[2] is True                                           # switched on the warning
    assert out[4] is True                                           # 0.3 is not below p_off: stay
    assert out[5] is True and s.step(0.9, -50, 0.1) is False        # back after 2 safe samples
