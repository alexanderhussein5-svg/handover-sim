from handover import config as C
from handover.strategies.base import Strategy


class EventTriggered(Strategy):
    """B: A5-style rule with hysteresis and time-to-trigger.
    Enter: optical below T1 - hys AND Wi-Fi above T2 + hys, held for TTT samples.
    Leave: optical above T1 + hys, held for TTT_BACK samples."""

    def __init__(self, t1=C.EV_T1, hys=C.EV_HYS, t2=C.EV_T2, hys_db=C.EV_HYS_DB,
                 ttt=C.EV_TTT, ttt_back=C.EV_TTT_BACK):
        self.t1, self.hys, self.t2, self.hys_db = t1, hys, t2, hys_db
        self.hold_in, self.hold_out = ttt, ttt_back
        super().__init__()

    def enter(self, opt, wifi, prob):
        return opt < self.t1 - self.hys and wifi > self.t2 + self.hys_db

    def leave(self, opt, wifi, prob):
        return opt > self.t1 + self.hys
