"""Run independent native Softwell probe plans in bounded parallel batches.

python3 tools/softwell_batch.py CHAT CHECK --workers 2 --frozen
python3 tools/softwell_batch.py CHAT CHECK --workers 2 < problems.jsonl

Default input is up to 4096 JSON lines with rows, targets and budget.
By default, small batches stay serial. For larger jobs the scheduler can
start a second process. --workers sets an explicit upper bound (up to four,
with at least 96 cases per worker). Plans go to stdout in request order
after all workers succeed. Timing and load information go to stderr.
Use trusted native chat and probecheck binaries.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from benchmark_costs import invoke
from benchmark_probes import challenge, integer, replay, require, snapshot, unique_keys


def train(chat):
    """Train once in isolation. Pass only the two records and profile marker."""
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        profile = root / ".pi-profile"
        profile.mkdir()
        (profile / "active").write_bytes(b"1\n")
        reply, milliseconds = invoke(root, chat, "ask", "Optimize Softwell")
        require("Promoted Softwell optimization." in reply, "optimization failed")
        files = {name: (profile / name).read_bytes()
                 for name in ("active", "probe_search.state", "probe_execution.state")}
        require(all(files.values()), "incomplete optimization")
        return files, milliseconds


def frozen():
    from probe_trials.suite import cases
    manifest = Path(__file__).resolve().parent / "probe_trials" / "frozen.json"
    return [challenge(case)[1] for seed in json.loads(manifest.read_text())["seeds"]
            for case in cases(seed)]


def stress():
    """Repeatable maximum-size inputs for comparing host throughput."""
    from random import Random
    rng = Random(620022)
    return [dict(rows=[[rng.randrange(2) for _ in range(8)] for _ in range(12)],
                 targets=[rng.randrange(6) for _ in range(12)], budget=3)
            for _ in range(4096)]


def requests(stream):
    problems = []
    for i, line in enumerate(stream, 1):
        require(i <= 4096 and len(line) <= 4096, "batch or line too large")
        p = json.loads(line, object_pairs_hook=unique_keys)
        require(type(p) is dict and p.keys() == {"rows", "targets", "budget"}, "invalid problem")
        rows, targets = p["rows"], p["targets"]
        require(type(rows) is list and 1 <= len(rows) <= 12, "invalid row count")
        require(type(rows[0]) is list and 1 <= len(rows[0]) <= 8, "invalid column count")
        require(type(targets) is list and len(targets) == len(rows), "invalid targets")
        require(integer(p["budget"], 3) and p["budget"] > 0, "invalid budget")
        for row in rows:
            require(type(row) is list and len(row) == len(rows[0]), "invalid row")
        require(all(integer(x, 1000000) for row in rows + [targets] for x in row), "invalid value")
        problems.append(p)
    require(problems, "empty batch")
    return problems


def schedule(problems, workers=None):
    require(workers is None or workers > 0, "expected a positive worker count")
    require(1 <= len(problems) <= 4096, "invalid batch size")
    # Estimate pair comparisons for masks plus the branching factor of the
    # finite-horizon planner. Each process independently rechecks the policy.
    weights = []
    for p in problems:
        rows, width = len(p["rows"]), len(p["rows"][0])
        weights.append(rows * (rows * (width + 1) + width ** p["budget"]))
    if workers is None:
        # A conservative crossover for this workload. On the development host
        # startup dominated 288 mixed trials (~0.4M units), while two workers
        # helped at 4032 mixed trials (~5.6M units).
        workers = 2 if sum(weights) >= 4_000_000 else 1
    cpus = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    if hasattr(os, "sched_getaffinity"):
        cpus = min(cpus, len(os.sched_getaffinity(0)))
    n = min(workers, max(1, cpus), 4, max(1, len(problems) // 96))
    if n == 1:
        return [list(range(len(problems)))]
    # Assign expensive tasks first and break ties by request or worker index.
    groups = [[] for _ in range(n)]
    load = [0] * n
    for i in sorted(range(len(weights)), key=weights.__getitem__, reverse=True):
        j = min(range(n), key=load.__getitem__)
        groups[j].append(i)
        load[j] += weights[i]
    return groups


def worker(check, files, problems, indices):
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        profile = root / ".pi-profile"
        profile.mkdir()
        for name, data in files.items():
            path = profile / name
            path.write_bytes(data)
            path.chmod(0o400)
        before = snapshot(root)
        lines = [json.dumps(problems[i], separators=(",", ":")) for i in indices]
        output, elapsed = invoke(root, check, "softwell", turns=lines)
        require(snapshot(root) == before, "worker changed its profile")
    lines = output.splitlines()
    require(len(lines) == len(indices), "worker returned wrong plan count")
    results = []
    for i, line in zip(indices, lines):
        plan = json.loads(line, object_pairs_hook=unique_keys)
        require(type(plan) is dict and plan.keys() == {"tree", "work"}
                and type(plan["work"]) is int and plan["work"] >= 0, "invalid plan")
        replay(**problems[i], tree=plan["tree"])
        results.append((i, plan))
    return results, elapsed


def run_batch(check, files, problems, workers=None):
    start = time.perf_counter()
    groups = schedule(problems, workers)
    if len(groups) == 1:
        batches = [worker(check, files, problems, groups[0])]
    else:
        # Threads supervise independent native processes with disjoint profiles.
        with ThreadPoolExecutor(max_workers=len(groups)) as pool:
            jobs = [pool.submit(worker, check, files, problems, group) for group in groups]
            batches = [job.result() for job in jobs]
    plans = [None] * len(problems)
    for batch, _ in batches:
        for index, plan in batch:
            plans[index] = plan
    report = dict(cases=len(plans), workers=len(groups), per_worker=list(map(len, groups)),
                  worker_ms=[round(ms, 2) for _, ms in batches],
                  batch_ms=round(1000 * (time.perf_counter() - start), 2),
                  work=sum(p["work"] for p in plans))
    return plans, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chat", type=Path)
    parser.add_argument("check", type=Path)
    parser.add_argument("--workers", type=int, help="override automatic sizing (maximum 4)")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--frozen", action="store_true", help="replay the 288 published trials")
    source.add_argument("--stress", action="store_true", help="run 4096 generated full-size cases")
    args = parser.parse_args()
    try:
        require(args.workers is None or args.workers > 0, "expected a positive worker count")
        problems = None if args.frozen or args.stress else requests(sys.stdin)
        files, training = train(args.chat.resolve())
        if args.frozen:
            problems = frozen()
        elif args.stress:
            problems = stress()
        plans, report = run_batch(args.check.resolve(), files, problems, args.workers)
    except (ValueError, OSError, RecursionError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    report["training_ms"] = round(training, 2)
    print(json.dumps(report), file=sys.stderr)
    for plan in plans:
        print(json.dumps(plan, separators=(",", ":")))


if __name__ == "__main__":
    main()
