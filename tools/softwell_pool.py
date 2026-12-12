"""Reuse native Softwell workers across batches of independent problems.

    files, _ = softwell_batch.train(chat)
    with SoftwellPool(check, files) as pool:
        plans, report = pool.run_batch(problems)

Each process verifies a private copy of the policy on startup. A new policy
or any failed batch discards all workers and their timing history.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
import subprocess
import tempfile
from threading import Event, Lock, TIMEOUT_MAX, Timer
import time

from benchmark_probes import require, snapshot
from softwell_batch import (RECORDS, finish_batch, parse_plan, private_profile,
                            schedule, validate_problem, worker_request)
from softwell_schedule import AdaptiveScheduler


class _Worker:
    def __init__(self, resources, check, files):
        self.root = Path(resources.enter_context(tempfile.TemporaryDirectory()))
        self.before = private_profile(self.root, files)
        self.child = resources.enter_context(subprocess.Popen(
            [check, "worker"], cwd=self.root, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL))
        # Kill before closing the pipes and removing the working directory.
        resources.callback(self.child.kill)

    def exchange(self, request):
        # One outstanding request per pipe avoids filling both pipe buffers.
        self.child.stdin.write(request + b"\n")
        self.child.stdin.flush()
        reply = self.child.stdout.readline(4097)
        require(len(reply) <= 4096 and reply.endswith(b"\n"), "missing or oversized worker response")
        return reply

    def run(self, problems, indices, timeout):
        start = time.perf_counter()
        require(snapshot(self.root) == self.before, "worker profile changed")
        expired = Event()

        def expire():
            expired.set()
            self.child.kill()

        # A process watchdog covers blocked writes and reads on Windows too.
        watchdog = Timer(timeout, expire)
        watchdog.start()
        try:
            results = []
            for i in indices:
                request = worker_request(problems[i])
                results.append((i, parse_plan(problems[i], self.exchange(request))))
            # An invalid problem always returns null. Consume this delimiter
            # before publication so an extra plan cannot shift later replies.
            require(self.exchange(b"null").strip() == b"null", "unexpected extra plan")
        finally:
            watchdog.cancel()
            watchdog.join()
            if expired.is_set():
                raise subprocess.TimeoutExpired(self.child.args, timeout)
        require(self.child.poll() is None, "worker exited")
        require(snapshot(self.root) == self.before, "worker changed its profile")
        return results, 1000 * (time.perf_counter() - start)


class SoftwellPool:
    """A synchronous pool. Each call returns a complete batch or raises."""

    def __init__(self, check, files, workers=None, timeout=60):
        require(type(timeout) in (int, float) and 0 < timeout <= TIMEOUT_MAX, "invalid worker timeout")
        self.check = Path(check).resolve()
        self.files = files
        self.limit = workers
        self.timeout = timeout
        self._lock = Lock()
        self._closed = False
        self._resources = ExitStack()
        self._workers = []
        self._verified = None
        self.scheduler = AdaptiveScheduler(self.limit)

    def __enter__(self):
        require(not self._closed, "pool is closed")
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        with self._lock:
            self._closed = True
            self._reset()

    def _reset(self):
        self._workers.clear()
        self._verified = None
        self.scheduler = AdaptiveScheduler(self.limit)
        self._resources.close()

    def run_batch(self, problems, files=None):
        """Optionally replace the evidence. Compare exact bytes on every call."""
        with self._lock:
            require(not self._closed, "pool is closed")
            try:
                if files is not None:
                    self.files = files
                return self._run(problems)
            except BaseException:
                self._reset()
                raise

    def _run(self, problems):
        start = time.perf_counter()
        require(type(problems) is list and 1 <= len(problems) <= 4096, "invalid batch size")
        for problem in problems:
            validate_problem(problem)
        require(type(self.files) is dict and self.files.keys() == set(RECORDS)
                and all(type(v) is bytes for v in self.files.values()), "invalid worker records")
        if self.files != self._verified:
            self._reset()
            self._verified = self.files.copy()
        warm = len(self._workers)
        groups = schedule(problems, self.scheduler.choose(problems, warm))
        while len(self._workers) < len(groups):
            self._workers.append(_Worker(self._resources, self.check, self._verified))

        if len(groups) == 1:
            batches = [self._workers[0].run(problems, groups[0], self.timeout)]
        else:
            with ThreadPoolExecutor(max_workers=len(groups)) as pool:
                jobs = [pool.submit(worker.run, problems, ids, self.timeout)
                        for worker, ids in zip(self._workers, groups)]
                batches = [job.result() for job in jobs]
        require(self.files == self._verified, "policy changed during batch")
        plans, report = finish_batch(start, problems, groups, batches)
        self.scheduler.observe(problems, len(groups), warm, 1000 * (time.perf_counter() - start))
        report.update(started=max(0, len(groups) - warm), reused=min(warm, len(groups)))
        return plans, report
