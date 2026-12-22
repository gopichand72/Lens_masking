"""Per-image phase stopwatch used for timing.csv."""
import time


class _Stopwatch:
    def __init__(self):
        self.t0 = self.t = time.perf_counter()
        self.d = {}

    def lap(self, name):
        n = time.perf_counter()
        self.d[name] = self.d.get(name, 0.0) + (n - self.t)
        self.t = n

    def total(self):
        return self.t - self.t0
