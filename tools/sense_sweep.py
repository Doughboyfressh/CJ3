"""Optional regression sweep. Run python3 tools/sense_sweep.py out/sensecheck.

Enumerate one short approach per reachable nominal post-failure state in
the specified movement grammar. The 70 smaller test histories are drawn
from this population. This is not an additional blind sample.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from heapq import heappop, heappush
from itertools import product
import json
from pathlib import Path

if __package__:
    from . import test_sense_stress as stress
else:
    import test_sense_stress as stress


def advance(state, moves):
    """Track energy, heat and fatigue, rejecting interrupted movements."""
    e, t, f = state
    for move in moves:
        if move in "DHB":  # release, lower and retract
            continue
        if move == "X":
            e, t, f = min(e + 30, 100), max(t - 12, 20), max(f - 30, 0)
            continue
        if t >= 45 or f >= 80:
            return None
        if move == "U" and (f > 25 or t > 35 or e < 50):
            return None  # the two prior six-unit lifts must succeed
        cost = {"R": 2, "L": 2, "A": 2, "G": 1, "U": 14}[move]
        e -= cost
        t += (cost + 2) // 3
        f += cost + (6 if move == "U" else 0)
    return e, t, f


def routes():
    # Freeze the exclusions used to generate the original population.
    # The later boundary challenge was added after this sweep was defined.
    old = {row[1] for row in stress.cases()}
    old.update(["AGUHUH", "RAGUHUH", "RRAXGUHUH"])
    old.update("AGUHUHD" + "BA" * n + "G" for n in range(12))
    blocked = {stress.start_state(p.index("A") + 1, p, 2, d, 0)[0]
               for p in old for d in range(6)}
    queue, seen, paths = [], set(), {}
    for strides in range(12):
        path = "R" * strides + "AG"
        heappush(queue, (len(path), path, advance((100, 20, 0), path), 0))
    while queue:
        length, path, state, successes = heappop(queue)
        # All patterns return to the same grip. Only stations beyond the
        # first allow stepping back. Keep the shortest path per search key.
        can_back = path.startswith("R")
        key = state, successes, can_back
        if key in seen:
            continue
        seen.add(key)
        e, t, f = state
        if successes == 2 and f < 80 and t < 45 and e >= 24 and (f > 25 or t > 35 or e < 50):
            at = path.index("A") + 1
            starts = [stress.start_state(at, path, 2, d, 0)[0] for d in range(6)]
            if blocked.isdisjoint(starts):
                paths.setdefault(starts[0], (at, path))
        for moves in ("UH", "X", "DG", "DBAG", "DBLRAG"):
            if length + len(moves) > 64:
                continue
            if moves == "DBLRAG" and (not can_back or f > 39):
                continue
            after = advance(state, moves)
            if after is not None:
                count = min(2, successes + (moves == "UH"))
                heappush(queue, (length + len(moves), path + moves, after, count))
    return list(paths.values())


def score(paths, model):
    totals, states, errors = Counter(), set(), set()
    for offset in range(0, len(paths), 64):
        rows = [[at, path, k, d, m] for at, path in paths[offset:offset + 64]
                for d, m, k in product(range(1, 6), range(2), range(3))]
        runs = stress.query([["route", model, *r] for r in rows])
        for row, run in zip(rows, runs):
            s = stress.start_state(*row)
            states.add(s)
            pair = stress.probe(s, 3)[1], stress.probe(s, 27)[1]
            target = {(1, 1): 0, (0, 0): 1, (0, 1): 2}[pair]
            ops, bits, prediction = stress.replay(model, s)
            rests = sum(op % 4 for op in ops)
            cost = 2 * len(ops) + rests
            if target != row[2] or not run or (
                    run["ops"], run["bits"], run["prediction"], run["cost"]
            ) != (ops, bits, prediction, cost):
                raise AssertionError((model, row, run))
            # A second probe after success requires lowering and releasing.
            actions = cost + (2 if len(bits) == 2 and bits[0] else 0)
            totals.update(correct=prediction == target, wrong=prediction not in (-1, target),
                          unknown=prediction == -1, probes=len(ops), rests=rests, actions=actions)
            if prediction not in (-1, target):
                errors.add(s)
    return dict(totals, distinct=len(states), distinct_wrong=len(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checker", type=Path)
    stress.CHECK = parser.parse_args().checker.resolve()
    paths = routes()
    if len(paths) != 8547:
        raise AssertionError(f"Unexpected number of histories: {len(paths)}")
    models = {"deep": stress.query([["deep"]])[0]["model"], **stress.BASELINES}
    print(f"{len(paths)} histories, {30 * len(paths)} trials per policy", flush=True)
    with ThreadPoolExecutor(max_workers=len(models)) as pool:
        jobs = {name: pool.submit(score, paths, model) for name, model in models.items()}
        for name, job in jobs.items():
            print(name, json.dumps(dict(model=models[name], **job.result())), flush=True)


if __name__ == "__main__":
    main()
