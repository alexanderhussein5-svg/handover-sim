from handover import config as C
from handover.strategies.base import Strategy


class MLPredictor(Strategy):
    """C: switch when the model's failure probability reaches p_on, so the switch happens BEFORE the failure.
    Return to optical when the probability is low again and the optical level has recovered."""

    def __init__(self, p_on=0.5, p_off=C.ML_P_OFF, hold=C.ML_HOLD, back_level=C.BACK_LEVEL, back_hold=C.BACK_HOLD,
                 wifi_gate=C.WIFI_GATE):
        self.p_on, self.p_off, self.back_level, self.wifi_gate = p_on, p_off, back_level, wifi_gate
        self.hold_in, self.hold_out = hold, back_hold
        super().__init__()

    def enter(self, opt, wifi, prob):
        return prob >= self.p_on and wifi > self.wifi_gate

    def leave(self, opt, wifi, prob):
        return prob < self.p_off and opt > self.back_level
