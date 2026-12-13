"""Compare untrained and practiced shifts on the same native workloads.

Each block uses a new profile and a distinct pseudo-random stream for
training, the job-size sample, and testing. Both policies see the same
test jobs. Practice costs are separate from held-out measurements.
"""
import argparse
from collections import Counter
from pathlib import Path
import random

from benchmark_body_watch import play, score


def draw(rng, old, percentage):
    # One change at most. Loss probability is 10% in every mixture.
    event = rng.randrange(100)
    if event < percentage:
        return rng.randint(old + 1, 12)
    return rng.randint(1, old - 1) if event >= 90 else old


def schedule(rng, old, percentage, history):
    when, new = rng.randint(1, 8), draw(rng, old, percentage)
    return "mixed", old, when, new, history, [rng.randint(1, 48) for _ in range(8)]


def prompt(case, command):
    _, _, when, new, history, jobs = case
    return " ".join(map(str, [command, when, new, *history, "|", *jobs]))


def evaluate(chat, percentage, seed, count):
    results = [Counter(), Counter()]
    measured = []
    for old in range(2, 12):
        root = seed + old * 3
        work = random.Random(root)
        train = random.Random(root + 1)
        test = random.Random(root + 2)
        history = [work.randint(1, 48) for _ in range(48)]
        practice = [schedule(train, old, percentage, history) for _ in range(96)]
        evaluation = [schedule(test, old, percentage, history) for _ in range(count)]
        held_out = [prompt(row, "Body shift") for row in evaluation]
        lines = held_out + [prompt(row, "Body practice") for row in practice]
        learned = [prompt(row, "Body economy") for row in evaluation]
        replies = play(chat, old, lines + ["Body outlook trace"] + learned)
        records = []
        for case, row in zip(practice, replies[count:count + len(practice)]):
            score(case, row)
            if row["assigned"] is not None:
                slot = row["assigned"]
                gain = case[3] > old and case[2] <= slot
                records.append(slot if gain else -slot)
                if row["reading"] != records[-1]:
                    raise ValueError("practice reading disagrees with observable boundary")
        outlook = replies[-count - 1]
        if outlook["records"] != records:
            raise ValueError("memory diverged from practice")
        measured.append(outlook["per_mille"])
        for case, before, after in zip(evaluation, replies[:count], replies[-count:]):
            if after.get("gain_per_mille") != measured[-1] or "gain_per_mille" in before:
                raise ValueError("held-out shifts changed the learned rate")
            for counters, row in zip(results, (before, after)):
                counters.update(score(case, row))
                new = case[3]
                counters["gains"] += new > old
                counters["losses"] += new < old
                counters["gains_found"] += new > old and row["updated"] == new
                counters["losses_found"] += new < old and row["updated"] == new
                counters["false_changes"] += new == old and row["updated"] != old
    print(f"Gain probability {percentage}%, loss probability 10%, {count * 10} test shifts")
    print(f"Learned rates in parts per thousand by initial limit 2 to 11: {measured}")
    for policy, result in zip(("Untrained", "Practiced"), results):
        print(f"{policy}: gains {result['gains_found']}/{result['gains']}, "
              f"losses {result['losses_found']}/{result['losses']}, false changes "
              f"{result['false_changes']}, attempts {result['attempts']}, "
              f"overloads {result['overloads']}, actions {result['actions']}, "
              f"rests {result['rests']}, stale jobs {result['stale_jobs']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chat", type=Path)
    parser.add_argument("--seed", type=int, default=187103)
    parser.add_argument("--count", type=int, default=96, help="test shifts per starting limit")
    parser.add_argument("--gain", type=int, choices=range(91))
    args = parser.parse_args()
    if not 1 <= args.count <= 512:
        parser.error("--count must be between 1 and 512")
    for frequency in (5, 45, 85) if args.gain is None else (args.gain,):
        evaluate(args.chat.resolve(), frequency, args.seed, args.count)
