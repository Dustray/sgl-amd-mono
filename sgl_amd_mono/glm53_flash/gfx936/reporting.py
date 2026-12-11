"""Coalesced status snapshots without shared-filesystem I/O on the decode path."""

import threading
import time


class StatusReporter:
    def __init__(self, write, interval=1.0):
        if interval < 0:
            raise ValueError("Status snapshot interval must be nonnegative")
        self.write, self.interval = write, interval
        self.condition = threading.Condition()
        self.latest = None
        self.closed = False
        self.error = None
        self.thread = threading.Thread(
            target=self._run, name="glm-status-writer", daemon=True
        )
        self.thread.start()

    def submit(self, status):
        with self.condition:
            if self.closed:
                return
            self.latest = status
            self.condition.notify()

    def _run(self):
        last = -float("inf")
        while True:
            with self.condition:
                while self.latest is None and not self.closed:
                    self.condition.wait()
                if self.latest is None and self.closed:
                    return
                remaining = last + self.interval - time.monotonic()
                if remaining > 0 and not self.closed:
                    self.condition.wait(remaining)
                    continue
                status, self.latest = self.latest, None
            try:
                self.write(status)
                self.error = None
            except Exception as error:
                self.error = repr(error)
            last = time.monotonic()

    def close(self, timeout=5):
        with self.condition:
            self.closed = True
            self.condition.notify()
        self.thread.join(timeout)
