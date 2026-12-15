"""Peak memory of this process and everything it started (FFmpeg, the Chromium of the FX/prop runners) — task TASK-032.

The Phase 4 done test says "no out-of-memory on the E14"; this is the number that backs it. A sampler thread adds up the
resident set of the process and its children every `interval` seconds; the peak is what a run needed at its worst moment
that the sampler saw, so it can miss a spike shorter than the interval (reported as `interval_s`).
"""

from __future__ import annotations

import threading
import time

import psutil

MB = 1024 * 1024


def total_mb() -> float:
    """Installed RAM in MB."""
    return psutil.virtual_memory().total / MB


def tree_rss_mb(proc: psutil.Process | None = None) -> float:
    proc = proc or psutil.Process()
    total = 0
    for p in [proc, *proc.children(recursive=True)]:
        try:
            total += p.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return total / MB


class PeakMemory:
    """`with PeakMemory() as m: ...` then `m.peak_mb`, `m.start_mb`, `m.samples`."""

    def __init__(self, interval: float = 0.1):
        self.interval = interval
        self.peak_mb = 0.0
        self.start_mb = 0.0
        self.samples = 0
        self.seconds = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc = psutil.Process()

    def _sample(self) -> None:
        self.peak_mb = max(self.peak_mb, tree_rss_mb(self._proc))
        self.samples += 1

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self._sample()

    def __enter__(self) -> "PeakMemory":
        self.start_mb = tree_rss_mb(self._proc)
        self.peak_mb = self.start_mb
        self._t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        self._sample()
        self.seconds = time.perf_counter() - self._t0

    def report(self) -> dict:
        return {"peak_rss_mb": round(self.peak_mb, 1), "start_rss_mb": round(self.start_mb, 1), "samples": self.samples,
                "interval_s": self.interval, "total_ram_mb": round(total_mb())}
