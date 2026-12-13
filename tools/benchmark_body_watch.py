"""Measure simulated strength changes through native chat, in isolated profiles.

Run python3 tools/benchmark_body_watch.py out/pi-chat --suite uniform
and repeat with --command "Body shift" for a paired comparison.
For each initial strength and change slot, all 12 resulting strengths
get the same history and jobs. Training and evaluation use separate draws.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import subprocess
import tempfile

STRENGTHS = range(1, 13)
SLOTS = range(1, 9)
PRESETS = {
    "Mixed": ([20, 32, 30, 44, 45, 30, 31, 28], [12, 14, 6, 48, 19, 6, 23, 35]),
    "Light": ([5, 4, 3, 2], [5, 4, 2, 3, 4, 2, 6, 4]),
    "Heavy": ([48, 48, 48], [48] * 8),
}


def cases(suite, seed):
    if suite == "replay":
        for name, (history, jobs) in PRESETS.items():
            for when in SLOTS:
                for new in STRENGTHS:
                    yield (name, 6, when, new, history, jobs)
        return
    rng = random.Random(seed)

    def draw():
        if suite == "small" and rng.randrange(7):
            return rng.randint(1, 6)
        return rng.randint(20 if suite == "small" else 1, 48)

    for old in STRENGTHS:
        for when in SLOTS:
            history = [draw() for _ in range(24)]
            jobs = [draw() for _ in SLOTS]
            for new in STRENGTHS:
                yield (suite, old, when, new, history, jobs)


def play(chat, old, requests):
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "out").mkdir()
        profile = Path(folder) / ".pi-profile"
        profile.mkdir()
        (profile / "active").write_bytes(b"1\n")
        lines = ["Body learn", f"Body adapt {old}", *requests]
        out = subprocess.check_output([chat], cwd=folder, encoding="utf-8",
                                      input="\n".join(lines) + "\n", timeout=180)
        replies = out.splitlines()
        if len(replies) != len(lines) + 1 or not replies[-1].startswith("Goodbye."):
            raise ValueError("incomplete native response")
        return [json.loads(row) for row in replies[2:-1]]


def score(case, run):
    _, old, when, new, _, jobs = case
    if run["old"] != old or len(run["jobs"]) != len(jobs):
        raise ValueError(f"unexpected initial state or shift length in {case}")
    counts = Counter(shifts=1, jobs=len(jobs), attempts=run["attempts"])
    for i, (job, total) in enumerate(zip(run["jobs"], jobs), 1):
        actual = old if i < when else new
        loads = job["loads"]
        if (not total == job["total"] == job["delivered"] == sum(loads)
                or len(loads) != job["lifts"] or not all(1 <= v <= actual for v in loads)):
            raise ValueError(f"invalid delivery in {case}, job {i}")
        if job["estimate"] not in (old, actual):
            raise ValueError(f"unsupported estimate in {case}, job {i}")
        counts["stale_jobs"] += job["estimate"] != actual
        counts.update(lifts=len(loads), work_overloads=job["overloads"], rests=job["rests"],
                      work_actions=job["actions"], steps=job["steps"],
                      optimal=(total + actual - 1) // actual)
    # A successful cargo trial already appears in the shipment. Count
    # its actions here and never charge a second attempt for that lift.
    loads = [Counter(job["loads"]) for job in run["jobs"]]
    for check in run["checks"]:
        i, reason = check["job"], check["reason"]
        actual = old if i < when else new
        # A failed attempt just above the old limit does not establish
        # that the old limit itself still holds. A loss can remain hidden.
        screen_failed = reason == "cargo" and check["trials"][0]["outcome"] == "overload"
        expected = check["old"] if screen_failed else actual
        if not 1 <= i <= len(jobs) or check["updated"] != expected:
            raise ValueError(f"inaccurate check in {case}")
        counts["checks"] += 1
        for trial in check["trials"]:
            failed = trial["load"] > actual
            if trial["outcome"] != ("overload" if failed else "lifted"):
                raise ValueError(f"bad trial in {case}")
            delivered = trial.get("delivered", 0)
            if delivered:
                loads[i - 1][delivered] -= 1
                if failed or delivered != trial["load"] or loads[i - 1][delivered] < 0:
                    raise ValueError(f"false cargo credit in {case}")
            # Earlier chat traces omit trial actions. A fresh trial takes
            # station - 1 strides followed by reach, grip and lift.
            actions = trial["actions"] if "actions" in trial else trial["at"] + 2
            counts.update(tests=int(not delivered), test_overloads=int(failed),
                          trial_actions=actions, steps=trial["steps"], rests=trial.get("rests", 0))
            phase = "recovery" if reason == "overload" else reason
            counts[f"{phase}_trial_overloads"] += failed
    if (run["updated"] != run["jobs"][-1]["estimate"]
            or run["work_attempts"] != counts["lifts"] + counts["work_overloads"]
            or run["check_attempts"] != counts["tests"]
            or run["attempts"] != counts["lifts"] + counts["work_overloads"] + counts["tests"]):
        raise ValueError(f"inconsistent accounting in {case}")
    counts["correct"] = int(run["updated"] == new)
    counts["immediate"] = int(run["jobs"][when - 1]["estimate"] == new)
    counts["actions"] = counts["work_actions"] + counts["trial_actions"]
    counts["overloads"] = counts["work_overloads"] + counts["test_overloads"]
    counts["excess_attempts"] = counts["attempts"] - counts["optimal"]
    return counts


def evaluate(chat, suite, seed, command, output=None):
    groups = {key: Counter() for key in ("gain", "loss", "stable", "all")}
    batch = list(cases(suite, seed))
    for old in STRENGTHS:
        subset = [case for case in batch if case[1] == old]
        if not subset:
            continue
        prompts = [" ".join(map(str, [command, when, new, *history, "|", *jobs]))
                   for _, _, when, new, history, jobs in subset]
        rows = play(chat.resolve(), old, prompts)
        for case, row in zip(subset, rows):
            new = case[3]
            kind = "gain" if new > old else "loss" if new < old else "stable"
            results = score(case, row)
            groups[kind].update(results)
            groups["all"].update(results)
            if output is not None:
                print(json.dumps({"case": case, "run": row}, separators=(",", ":")), file=output)
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chat", type=Path)
    parser.add_argument("--suite", choices=["uniform", "small", "replay"], default="uniform")
    parser.add_argument("--seed", type=int, default=902613)
    parser.add_argument("--command", choices=["Body watch", "Body shift"], default="Body watch")
    parser.add_argument("--traces", type=Path, help="write raw responses to a new JSONL file")
    args = parser.parse_args()
    if args.traces:
        with args.traces.open("x", encoding="utf-8") as stream:
            groups = evaluate(args.chat, args.suite, args.seed, args.command, stream)
    else:
        groups = evaluate(args.chat, args.suite, args.seed, args.command)
    print(json.dumps(groups, indent=2))


if __name__ == "__main__":
    main()
