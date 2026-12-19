"""Account for the union of active intervals within a parallel search wave."""

from threading import Lock
import time


def active_seconds(intervals):
    total = end = 0.0
    for start, stop in sorted(intervals):
        total += max(0.0, stop - max(start, end))
        end = max(end, stop)
    return total


class SearchWave:
    def __init__(self, limit):
        self.limit = limit
        self.lock = Lock()
        self.started = {}
        self.closed = {}

    def set_running(self, slot, running):
        with self.lock:
            now = time.monotonic()
            if running:
                self.started.setdefault(slot, now)
            elif slot in self.started:
                self.closed.setdefault(slot, []).append((self.started.pop(slot), now))

    def intervals(self, slot):
        with self.lock:
            if slot in self.started:
                raise RuntimeError("Cannot settle an active search slot")
            return self.closed.get(slot, [])[:]

    def expired(self):
        with self.lock:
            now = time.monotonic()
            intervals = [span for spans in self.closed.values() for span in spans]
            intervals.extend((start, now) for start in self.started.values())
            return active_seconds(intervals) >= self.limit
