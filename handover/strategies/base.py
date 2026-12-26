"""One interface for all strategies: step(opt, wifi, prob) -> True if the system wants Wi-Fi now.
A strategy only sees what a receiver can observe (measured optical level, Wi-Fi RSSI, model probability)."""


class Strategy:
    hold_in = 1       # consecutive samples the 'enter' condition must hold before switching to Wi-Fi
    hold_out = 1      # consecutive samples the 'leave' condition must hold before returning to optical

    def __init__(self):
        self.reset()

    def reset(self):
        self.on_wifi, self._c_in, self._c_out = False, 0, 0

    def enter(self, opt, wifi, prob):      # should we move to Wi-Fi?
        raise NotImplementedError

    def leave(self, opt, wifi, prob):      # is it safe to return to optical?
        raise NotImplementedError

    def step(self, opt, wifi, prob=None):
        if not self.on_wifi:
            self._c_in = self._c_in + 1 if self.enter(opt, wifi, prob) else 0
            if self._c_in >= self.hold_in:
                self.on_wifi, self._c_out = True, 0
        else:
            self._c_out = self._c_out + 1 if self.leave(opt, wifi, prob) else 0
            if self._c_out >= self.hold_out:
                self.on_wifi, self._c_in = False, 0
        return self.on_wifi
