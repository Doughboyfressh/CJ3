"""Compare three native policies across pairs of shifts with one shared check.

The second shift has new orders and no new strength change. Each policy
receives the same practice, first-shift jobs and return jobs. Totals exclude
practice and probes of whether changing the second shift alters the first.
"""
import argparse
from collections import Counter
from pathlib import Path
import random

from benchmark_body_practice import prompt, schedule
from benchmark_body_watch import play, score


POLICIES = ("shift", "economy", "return")


def summarize(case, row):
    totals = score(case, row)
    _, old, when, new, _, jobs = case
    checks = row["checks"]
    placed = [c["job"] for c in checks if c["reason"] == "cargo"]
    if len(placed) > 1 or any(i > 8 for i in placed):
        raise ValueError("voluntary check outside the shared budget")
    found = bool(placed and new > old and when <= placed[0])
    recovered = new < old and any(t > new for t in jobs[when - 1:])
    first_loss = new < old and any(t > new for t in jobs[when - 1:8])
    if (row["jobs"][7]["estimate"] != (new if found or first_loss else old)
            or row["updated"] != (new if found or recovered else old)):
        raise ValueError("estimate contradicts available observations")
    first = sum(job["lifts"] + job["overloads"] for job in row["jobs"][:8])
    first += sum(t["delivered"] == 0 for c in checks if c["job"] <= 8 for t in c["trials"])
    return Counter(attempts=totals["attempts"], actions=totals["actions"],
                   overloads=totals["overloads"], rests=totals["rests"],
                   shift_1=first, shift_2=totals["attempts"] - first,
                   shifts=2, gains=new > old, found=found, losses=new < old,
                   recovered=recovered, checked=len(placed))


def first_shift(row):
    return row["jobs"][:8], [c for c in row["checks"] if c["job"] <= 8]


def evaluate(chat, percentage, seed):
    totals = {policy: Counter() for policy in POLICIES}
    for old in range(2, 12):
        index = seed + old * 3
        work, train, test, later = (random.Random(index + n) for n in (0, 1, 2, 3000000))
        history = [work.randint(1, 48) for _ in range(48)]
        practice = [schedule(train, old, percentage, history) for _ in range(96)]
        lines = [prompt(case, "Body practice") for case in practice] + ["Body outlook trace"]
        cases = []
        for _ in range(96):
            case = schedule(test, old, percentage, history)
            second = [later.randint(1, 48) for _ in range(8)]
            cases.append((*case[:-1], case[-1] + second))
            for policy in POLICIES:
                lines.append(prompt(case, "Body " + policy) + " | " + " ".join(map(str, second)))
        # Change only the return orders for one pair per block.
        for policy in POLICIES:
            lines.append(prompt(case, "Body " + policy)
                         + " | " + " ".join(str(49 - t) for t in second))
        replies = play(chat, old, lines + ["Body outlook trace"])
        for case, row in zip(practice, replies):
            score(case, row)
        outlook = replies[len(practice)]
        observed = [r["reading"] for r in replies[:len(practice)] if r["reading"] is not None]
        if outlook["records"] != observed or outlook != replies[-1]:
            raise ValueError("practice history changed during evaluation")
        results = iter(replies[len(practice) + 1:])
        for case in cases:
            runs = [next(results) for _ in POLICIES]
            for policy, row in zip(POLICIES, runs):
                rate = None if policy == "shift" else outlook["per_mille"]
                if row.get("gain_per_mille") != rate:
                    raise ValueError("policy did not use the intended rate")
                totals[policy].update(summarize(case, row))
        for original, changed in zip(runs, results):
            if first_shift(original) != first_shift(changed):
                raise ValueError("return orders changed earlier decisions")
    for label, counts in totals.items():
        print(percentage, label.capitalize(), dict(counts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chat", type=Path)
    parser.add_argument("--seed", type=int, default=774839)
    parser.add_argument("--gain", type=int, choices=(5, 45, 85))
    args = parser.parse_args()
    for frequency in (5, 45, 85) if args.gain is None else (args.gain,):
        evaluate(args.chat.resolve(), frequency, args.seed)
