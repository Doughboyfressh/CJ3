"""Run independent native Softwell probe plans in bounded parallel batches.

python3 tools/softwell_batch.py CHAT CHECK --workers 2 --frozen
python3 tools/softwell_batch.py CHAT CHECK --workers 2 < problems.jsonl
python3 tools/softwell_batch.py CHAT CHECK --serve < batches.jsonl

Default input is up to 4096 JSON lines with rows, targets and budget.
By default, small batches stay serial. For larger jobs the scheduler can
start a second process. --workers sets an explicit upper bound (up to four,
with at least 96 cases per worker). Plans go to stdout in request order
after all workers succeed. Timing and load information go to stderr.
With --serve each line is an array of problems. Each successful batch
returns one array of plans and keeps verified workers for the next batch.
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
from profile_checkpoint import ACTIVE_MARKERS
from softwell_schedule import cold_width, weights_for, worker_limit


RECORDS = ("active", "probe_search.state", "probe_execution.state")


def train(chat):
    """Train once in isolation. Pass only the two records and profile marker."""
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        profile = root / ".pi-profile"
        profile.mkdir()
        (profile / "active").write_bytes(b"1\n")
        reply, milliseconds = invoke(root, chat, "ask", "Optimize Softwell")
        require("Promoted Softwell optimization." in reply, "optimization failed")
        files = {name: (profile / name).read_bytes() for name in RECORDS}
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


def validate_problem(p):
    require(type(p) is dict and p.keys() == {"rows", "targets", "budget"}, "invalid problem")
    rows, targets = p["rows"], p["targets"]
    require(type(rows) is list and 1 <= len(rows) <= 12, "invalid row count")
    require(type(rows[0]) is list and 1 <= len(rows[0]) <= 8, "invalid column count")
    require(type(targets) is list and len(targets) == len(rows), "invalid targets")
    require(integer(p["budget"], 3) and p["budget"] > 0, "invalid budget")
    for row in rows:
        require(type(row) is list and len(row) == len(rows[0]), "invalid row")
    require(all(integer(x, 1000000) for row in rows + [targets] for x in row), "invalid value")


def requests(stream):
    problems = []
    for i, line in enumerate(stream, 1):
        require(i <= 4096 and len(line) <= 4096, "batch or line too large")
        p = json.loads(line, object_pairs_hook=unique_keys)
        validate_problem(p)
        problems.append(p)
    require(problems, "empty batch")
    return problems


def schedule(problems, workers=None):
    require(workers is None or workers > 0, "expected a positive worker count")
    require(1 <= len(problems) <= 4096, "invalid batch size")
    # Estimate pair comparisons for masks plus the branching factor of the
    # finite-horizon planner. Each process independently rechecks the policy.
    weights = weights_for(problems)
    if workers is None:
        workers = cold_width(weights)
    n = worker_limit(problems, workers)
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


def parse_plan(problem, line):
    plan = json.loads(line, object_pairs_hook=unique_keys)
    require(type(plan) is dict and plan.keys() == {"tree", "work"}
            and type(plan["work"]) is int and plan["work"] >= 0, "invalid plan")
    replay(**problem, tree=plan["tree"])
    return plan


def worker_records(files):
    """Take one complete snapshot for all workers, cold or persistent."""
    require(type(files) is dict, "invalid worker records")
    records = files.copy()
    require(records.keys() == set(RECORDS)
            and all(type(v) is bytes and 0 < len(v) <= 32768 for v in records.values())
            and records["active"] in ACTIVE_MARKERS, "invalid worker records")
    return records


def private_profile(root, files):
    files = worker_records(files)
    profile = root / ".pi-profile"
    profile.mkdir()
    for name, data in files.items():
        path = profile / name
        path.write_bytes(data)
        os.chmod(path, 0o400)
    return snapshot(root)


def worker_request(problem):
    """Bounded ASCII wire format for an already validated problem."""
    rows = problem["rows"]
    fields = [len(rows), len(rows[0]), problem["budget"]]
    for row in rows:
        fields.extend(row)
    fields.extend(problem["targets"])
    return " ".join(map(str, fields)).encode("ascii")


def worker(check, files, problems, indices):
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        before = private_profile(root, files)
        lines = [worker_request(problems[i]).decode("ascii") for i in indices]
        output, elapsed = invoke(root, check, "worker", turns=lines)
        require(snapshot(root) == before, "worker changed its profile")
    lines = output.splitlines()
    require(len(lines) == len(indices), "worker returned wrong plan count")
    results = [(i, parse_plan(problems[i], line)) for i, line in zip(indices, lines)]
    return results, elapsed


def run_batch(check, files, problems, workers=None):
    start = time.perf_counter()
    require(1 <= len(problems) <= 4096, "invalid batch size")
    for problem in problems:
        validate_problem(problem)
    records = worker_records(files)
    groups = schedule(problems, workers)
    if len(groups) == 1:
        batches = [worker(check, records, problems, groups[0])]
    else:
        # Threads supervise independent native processes with disjoint profiles.
        with ThreadPoolExecutor(max_workers=len(groups)) as pool:
            jobs = [pool.submit(worker, check, records, problems, group) for group in groups]
            batches = [job.result() for job in jobs]
    require(files == records, "policy changed during batch")
    return finish_batch(start, problems, groups, batches)


def finish_batch(start, problems, groups, batches):
    plans = [None] * len(problems)
    for batch, _ in batches:
        for index, plan in batch:
            plans[index] = plan
    report = dict(cases=len(plans), workers=len(groups), per_worker=list(map(len, groups)),
                  worker_ms=[round(ms, 2) for _, ms in batches],
                  batch_ms=round(1000 * (time.perf_counter() - start), 2),
                  work=sum(p["work"] for p in plans))
    return plans, report


def serve(check, files, workers, training):
    from softwell_pool import SoftwellPool

    limit = 4096 * 4097 + 3
    with SoftwellPool(check, files, workers) as pool:
        while line := sys.stdin.buffer.readline(limit + 1):
            require(len(line) <= limit, "batch too large")
            problems = json.loads(line, object_pairs_hook=unique_keys)
            plans, report = pool.run_batch(problems)
            report["training_ms"] = round(training, 2)
            training = 0
            print(json.dumps(report), file=sys.stderr, flush=True)
            print(json.dumps(plans, separators=(",", ":")), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chat", type=Path)
    parser.add_argument("check", type=Path)
    parser.add_argument("--workers", type=int, help="override automatic sizing (maximum 4)")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--frozen", action="store_true", help="replay the 288 published trials")
    source.add_argument("--stress", action="store_true", help="run 4096 generated full-size cases")
    source.add_argument("--serve", action="store_true", help="keep workers alive across JSON array batches")
    args = parser.parse_args()
    try:
        require(args.workers is None or args.workers > 0, "expected a positive worker count")
        problems = None if args.frozen or args.stress or args.serve else requests(sys.stdin)
        files, training = train(args.chat.resolve())
        if args.serve:
            return serve(args.check.resolve(), files, args.workers, training)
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
