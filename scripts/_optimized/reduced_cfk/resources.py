"""Shared resource budget for model construction and solver calls."""
from dataclasses import dataclass
import os
import time
import threading
from math import isfinite
from numbers import Integral


def available_workers():
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    return max(1, n // 2)


def memory_mb():
    """Current process resident memory in MiB, including OR-Tools allocations."""
    try:
        with open("/proc/self/statm") as file:
            return int(file.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20
    except (OSError, IndexError):
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


@dataclass(frozen=True)
class Limits:
    seconds: float = 60.0
    memory_mb: float = 2048.0
    max_candidates: int = 100_000
    max_orders: int | None = None
    max_facets: int = 1_000_000
    workers: int = 1

    def __post_init__(self):
        if not isfinite(self.seconds) or not isfinite(self.memory_mb) or self.seconds <= 0 or self.memory_mb <= 0:
            raise ValueError("Resource limits must be positive")
        if any(not isinstance(v, Integral) or v < 1 for v in (self.max_candidates, self.max_facets)):
            raise ValueError("Candidate and facet limits must be positive integers")
        if not isinstance(self.workers, Integral) or not 1 <= self.workers <= available_workers():
            raise ValueError("workers must use at most half the available cores")
        if self.max_orders is not None and (not isinstance(self.max_orders, Integral) or self.max_orders < 1):
            raise ValueError("max_orders must be positive or None")


class ResourceLimit(RuntimeError):
    pass


class Budget:
    def __init__(self, limits):
        self.limits = limits
        self.start = time.perf_counter()
        self.peak_mb = memory_mb()

    @property
    def remaining(self):
        return max(0.0, self.limits.seconds - (time.perf_counter() - self.start))

    def check(self):
        self.peak_mb = max(self.peak_mb, memory_mb())
        if self.remaining <= 0:
            raise ResourceLimit("time_limit")
        if self.peak_mb > self.limits.memory_mb:
            raise ResourceLimit("memory_limit")

    def configure(self, solver, workers=None):
        self.check()
        solver.parameters.max_time_in_seconds = self.remaining
        solver.parameters.num_search_workers = workers or self.limits.workers
        solver.parameters.max_memory_in_mb = int(self.limits.memory_mb)
        solver.parameters.random_seed = 0

    def solve(self, solver, model):
        """Stop CP-SAT when sampled process RSS exceeds the memory budget.

        This is a cooperative limit, sampled every 0.1 s, not an OS address
        space cap. Model construction is checked separately by callers.
        """
        finished = threading.Event()

        def monitor():
            while not finished.wait(.1):
                self.peak_mb = max(self.peak_mb, memory_mb())
                if self.peak_mb > self.limits.memory_mb or self.remaining <= 0:
                    solver.StopSearch()
                    return

        thread = threading.Thread(target=monitor, daemon=True)
        thread.start()
        try:
            return solver.Solve(model)
        finally:
            finished.set()
            thread.join()
            self.peak_mb = max(self.peak_mb, memory_mb())
