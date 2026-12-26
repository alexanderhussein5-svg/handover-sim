from handover import config as C
from handover.strategies.base import Strategy


class LossTriggered(Strategy):
    """A: switch only AFTER the optical level has stayed below the usable limit (waiting for loss)."""

    def __init__(self, thr=C.THR, hold=C.LOSS_HOLD, back_level=C.BACK_LEVEL, back_hold=C.BACK_HOLD, wifi_gate=C.WIFI_GATE):
        self.thr, self.back_level, self.wifi_gate = thr, back_level, wifi_gate
        self.hold_in, self.hold_out = hold, back_hold
        super().__init__()

    def enter(self, opt, wifi, prob):
        return opt < self.thr and wifi > self.wifi_gate     # no point switching into a Wi-Fi fade

    def leave(self, opt, wifi, prob):
        return opt > self.back_level
