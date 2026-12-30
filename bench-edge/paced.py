"""Isolate scheduling from model jitter on a virtual clock. No HTTP allowed.

Run each variant in its own interpreter. The same Gateway, VAD, screenshot
and executor as replay.py are used. Only the model is replaced by a
scripted selection policy. Timings here are prescribed, not measurements.
"""

import selectors


class VirtualSelector(selectors.DefaultSelector):
    """Advance timers immediately when no file descriptor has data."""

    now = 10000.0

    def select(self, timeout=None):
        ready = super().select(0)
        if not ready and timeout is not None and timeout > 0:
            self.now += timeout
        elif not ready and timeout is None:
            raise RuntimeError("No runnable task, wakeup or pending timer")
        return ready

    def seconds(self):
        return self.now

    def ns(self):
        return int(self.now * 1e9)


async def reject(*args, **kwargs):
    raise AssertionError("Offline scheduling test tried to contact a model")
