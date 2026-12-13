"""Compare two builds of examples/native/bodyworldcheck.pi.

Compile the driver in each checkout with its own compiler, then run
python3 tools/bench_sw_body.py BASELINE CANDIDATE --runs 5

Each sweep starts a fresh process and includes startup and output. Discard
one warmup pair, reverse the order each round and check every output.
Timings are observations only. Child CPU time is available on Unix.
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import tempfile
import time

try:
    import resource
except ImportError:  # Windows
    resource = None


CASES = 12 ** 3  # station, load, strength


def child_cpu():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def sweep(binary):
    with tempfile.TemporaryDirectory() as folder:
        if resource:
            cpu = child_cpu()
        start = time.perf_counter()
        data = subprocess.check_output([binary, "sweep"], cwd=folder, timeout=120)
        elapsed = {"wall_ms": (time.perf_counter() - start) * 1000}
        if resource:
            elapsed["cpu_ms"] = (child_cpu() - cpu) * 1000
    count = len(data.splitlines())
    if count != CASES:
        raise ValueError(f"{binary} produced {count} rows, expected {CASES}")
    return data, elapsed


def compare(baseline, candidate, runs):
    expected = None
    samples = {"baseline": {}, "candidate": {}}
    pair = [("baseline", baseline.resolve()), ("candidate", candidate.resolve())]
    for run in range(runs + 1):
        for name, binary in pair:
            data, elapsed = sweep(binary)
            if expected is None:
                expected = data
            if data != expected:
                raise ValueError(f"{binary} output differs from the baseline in round {run}")
            if run:
                for key, value in elapsed.items():
                    samples[name].setdefault(key, []).append(value)
        pair.reverse()
    report = {"cases": CASES, "sha256": hashlib.sha256(expected).hexdigest(), "runs": runs}
    for key, before in samples["baseline"].items():
        after = samples["candidate"][key]
        a, b = statistics.median(before), statistics.median(after)
        report[key] = {"baseline": before, "candidate": after,
                       "baseline_median": a, "candidate_median": b,
                       "candidate_over_baseline": b / a if a else None}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--runs", type=int, default=5, help="timed sweeps per binary")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    print(json.dumps(compare(args.baseline, args.candidate, args.runs), indent=2))
