"""Host scheduling for independent probe plans. Timing never selects a tree."""
from collections import defaultdict
from dataclasses import dataclass, field
from math import isfinite
import os


def weights_for(problems):
    """Estimate mask comparisons plus the branching factor of the planner."""
    weights = []
    for problem in problems:
        rows = len(problem["rows"])
        width = len(problem["rows"][0])
        weights.append(rows * (rows * (width + 1) + width ** problem["budget"]))
    return weights


def cold_width(weights):
    # Conservative crossover measured with one-shot processes on the mixed trials.
    return 2 if sum(weights) >= 4_000_000 else 1


def worker_limit(problems, workers=None):
    if workers is not None and (type(workers) is not int or workers < 1):
        raise ValueError("expected a positive worker count")
    if not 1 <= len(problems) <= 4096:
        raise ValueError("invalid batch size")
    cpus = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    if hasattr(os, "sched_getaffinity"):
        cpus = min(cpus, len(os.sched_getaffinity(0)))
    return min(workers or 4, max(1, cpus), 4, max(1, len(problems) // 96))


@dataclass
class _Timings:
    # At most four entries each. Retain no requests, profiles or predictions.
    cold: dict = field(default_factory=dict)
    rates: dict = field(default_factory=dict)
    observations: int = 0


class AdaptiveScheduler:
    """One scheduler per pool and evidence snapshot, updated after full validation.

    Group batches by powers of two in both case count and estimated total work.
    A cold measurement includes replay of policy evidence, so compare that time
    to the next warm run at the same width instead of training on it directly.
    """

    def __init__(self, workers=None):
        self.workers = workers
        self._history = defaultdict(_Timings)
        self.startup_ms = None

    def _timings(self, cases, work):
        return self._history[cases.bit_length(), work.bit_length()]

    def choose(self, problems, warm):
        limit = worker_limit(problems, self.workers)
        if limit == 1:
            return 1
        weights = weights_for(problems)
        work = sum(weights)
        times = self._timings(len(problems), work)
        ready = min(limit, warm)
        measured = [n for n in range(1, ready + 1) if n in times.rates]
        if not measured:
            return min(limit, cold_width(weights))
        # Try each already-started width once. Recheck one alternative every
        # 16 warm batches so changed host conditions can overturn an old result.
        for n in range(1, ready + 1):
            if n not in times.rates:
                return n
        fastest = min(times.rates[n] for n in measured)
        best = next(n for n in measured if times.rates[n] <= 1.05 * fastest)
        if ready > 1 and times.observations % 16 == 0:
            others = [n for n in measured if n != best]
            return others[(times.observations // 16 - 1) % len(others)]
        # Only grow a winning width by one. Under ideal scaling this saves
        # T(n)/(n+1) per batch. Require payback within at most eight repeats,
        # using fewer repeats when this workload has little history.
        if best == ready and ready < limit:
            saved = times.rates[best] * work / (best + 1)
            # Allow 200 ms for replay until the first paired observation.
            if saved * min(8, times.observations + 1) >= (self.startup_ms or 200):
                return best + 1
        return best

    def observe(self, problems, workers, warm, elapsed_ms):
        if (not isfinite(elapsed_ms) or elapsed_ms < 0 or not 1 <= len(problems) <= 4096
                or type(workers) is not int or not 1 <= workers <= 4):
            raise ValueError("invalid batch timing")
        work = sum(weights_for(problems))
        times = self._timings(len(problems), work)
        if workers > warm:
            times.cold[workers] = (work, elapsed_ms)
            return
        rate = elapsed_ms / work
        if workers in times.cold:
            cold_work, cold_ms = times.cold.pop(workers)
            overhead = cold_ms - rate * cold_work
            if overhead > 0:
                self.startup_ms = overhead if self.startup_ms is None else (self.startup_ms + overhead) / 2
        previous = times.rates.get(workers, rate)
        # Back off immediately on a large regression, smooth smaller variations.
        times.rates[workers] = rate if rate > previous * 1.25 else (rate + previous) / 2
        times.observations += 1
