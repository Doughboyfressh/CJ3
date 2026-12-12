"""Blind comparison of adaptive probes, with equally likely hypotheses.

Run python3 -B tools/benchmark_probes.py CHAT CHECK --suite suite.py
    --competitor first.py --competitor second.py --seed 1836914662

Only load trusted Python files. The suite's cases(seed) yields dictionaries
with family, rows, targets and budget. Each competitor's choose(rows, targets,
remaining) returns a zero-based column or None to abstain. Columns keep their
original indices after filtering. Learning finishes before the suite is loaded.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import runpy
import shutil
import tempfile

from benchmark_costs import invoke


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value, highest):
    return type(value) is int and 0 <= value <= highest


def challenge(case):
    family, rows, targets, budget = (case[k] for k in ("family", "rows", "targets", "budget"))
    require(isinstance(family, str) and family.strip(), "invalid family")
    require(type(rows) is list and 5 <= len(rows) <= 12, "expected 5 to 12 hypotheses")
    require(type(rows[0]) is list and 4 <= len(rows[0]) <= 8, "expected 4 to 8 columns")
    for row in rows:
        require(type(row) is list and len(row) == len(rows[0])
                and all(integer(v, 1000000) for v in row), "invalid outcome row")
    require(type(targets) is list and len(targets) == len(rows)
            and all(integer(t, 1000000) for t in targets), "invalid targets")
    require(integer(budget, 3) and budget > 0, "invalid budget")
    # Copy immediately in case the generator reuses its buffers.
    return family, dict(rows=[row[:] for row in rows], targets=targets[:], budget=budget)


def ceiling(rows, targets, budget):
    """Best (resolved worlds, negative total questions), including early stops."""
    @lru_cache(None)
    def solve(indices, left):
        if len({targets[i] for i in indices}) == 1:
            return len(indices), 0
        best = (0, 0)
        if left:
            for col in range(len(rows[0])):
                groups = {}
                for i in indices:
                    groups.setdefault(rows[i][col], []).append(i)
                if len(groups) > 1:
                    scores = [solve(tuple(group), left - 1) for group in groups.values()]
                    best = max(best, (sum(r for r, q in scores),
                                      sum(q for r, q in scores) - len(indices)))
        return best

    return solve(tuple(range(len(rows))), budget)


def replay(rows, targets, budget, *, tree=None, choose=None):
    """Validate every reachable action and charge each surviving world once."""
    resolved = set()

    def walk(indices, left, node):
        agreed = all(targets[i] == targets[indices[0]] for i in indices)
        if choose is None:
            require(type(node) is list and len(node) in (0, 2), "invalid tree")
            if not node:
                if agreed:
                    resolved.update(indices)
                return 0
            require(left and not agreed, "probe after budget or consensus")
            column, edges = node
        else:
            if agreed:
                resolved.update(indices)
                return 0
            if not left:
                return 0
            column = choose([rows[i][:] for i in indices], [targets[i] for i in indices], left)
            if column is None:
                return 0

        require(integer(column, len(rows[0]) - 1), "invalid probe column")
        outcomes = {rows[i][column] for i in indices}
        require(len(outcomes) > 1, "constant or repeated probe")
        children = {}
        if choose is None:
            require(type(edges) is list, "invalid branches")
            for edge in edges:
                require(type(edge) is list and len(edge) == 2, "invalid branch")
                value, child = edge
                require(integer(value, 1000000) and value not in children, "invalid or duplicate outcome")
                children[value] = child
            require(children.keys() == outcomes, "missing or impossible branch")
        cost = len(indices)
        for value in sorted(outcomes):
            group = [i for i in indices if rows[i][column] == value]
            cost += walk(group, left - 1, children.get(value))
        return cost

    questions = walk(list(range(len(rows))), budget, tree)
    return resolved, questions


def snapshot(root):
    return {p.relative_to(root): p.read_bytes() if p.is_file() else None
            for p in root.rglob("*")}


def unique_keys(pairs):
    data = dict(pairs)
    require(len(data) == len(pairs), "duplicate JSON key")
    return data


def plans(root, check, cases):
    before = snapshot(root)
    requests = [json.dumps(case, separators=(",", ":")) for _, case in cases]
    output, _ = invoke(root, check, "plan", turns=requests)
    require(snapshot(root) == before, "planning changed persistent state")
    lines = output.splitlines()
    require(len(lines) == len(cases), "expected one plan per case")
    results = []
    for line, (_, case) in zip(lines, cases):
        plan = json.loads(line, object_pairs_hook=unique_keys)
        require(type(plan) is dict and plan.keys() == {"tree", "work"}
                and type(plan["work"]) is int and plan["work"] >= 0, "invalid plan record")
        solved, cost = replay(**case, tree=plan["tree"])
        results.append((solved, cost, plan["work"]))
    return results


def native(chat, check, suite, seed):
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder) / "run"
        pristine = Path(folder) / "pristine"
        trained = Path(folder) / "trained"
        profile = root / ".pi-profile"
        profile.mkdir(parents=True)
        (profile / "active").write_text("1\n")
        # Exercise the pristine planner before training without opening the suite.
        smoke = dict(rows=[[i] * 4 for i in range(5)], targets=[0] * 5, budget=1)
        plans(root, check, [("smoke", smoke)])
        shutil.copytree(root, pristine)
        reply, _ = invoke(root, chat, turns=["Research probes"])
        require("Promoted probe search" in reply, "probe search was not promoted")
        cases = [challenge(case) for case in runpy.run_path(str(suite))["cases"](seed)]
        require(cases, "empty challenge suite")

        # Replay identical cases at the same path with each profile in isolation.
        root.rename(trained)
        pristine.rename(root)
        parent = plans(root, check, cases)
        root.rename(pristine)
        trained.rename(root)
        learned = plans(root, check, cases)
        return cases, parent, learned


def tally(stats, worlds, optimum, results):
    stats["cases"] = stats.get("cases", 0) + 1
    stats["worlds"] = stats.get("worlds", 0) + worlds
    ceiling_stats = stats.setdefault("ceiling", dict(resolved=0, questions=0))
    ceiling_stats["resolved"] += optimum[0]
    ceiling_stats["questions"] -= optimum[1]
    learned, cost, _ = results["learned"]
    score = (len(learned), -cost)
    for name, (resolved, questions, work) in results.items():
        other = (len(resolved), -questions)
        require(other <= optimum, "score exceeds exact optimum")
        arm = stats.setdefault("methods", {}).setdefault(
            name, dict(resolved=0, abstained=0, questions=0, optimal_cases=0))
        arm["resolved"] += len(resolved)
        arm["abstained"] += worlds - len(resolved)
        arm["questions"] += questions
        arm["optimal_cases"] += other == optimum
        if work is not None:
            arm["work"] = arm.get("work", 0) + work
        if name == "learned":
            continue
        delta = stats.setdefault("learned_vs", {}).setdefault(
            name, dict(wins=0, ties=0, losses=0, cases_gained=0, cases_lost=0,
                       resolutions_gained=0, resolutions_lost=0))
        delta["wins" if score > other else "losses" if score < other else "ties"] += 1
        delta["cases_gained"] += len(learned) > len(resolved)
        delta["cases_lost"] += len(learned) < len(resolved)
        delta["resolutions_gained"] += len(learned - resolved)
        delta["resolutions_lost"] += len(resolved - learned)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chat", type=Path)
    parser.add_argument("check", type=Path)
    parser.add_argument("--suite", required=True, type=Path)
    parser.add_argument("--competitor", action="append", default=[], type=Path)
    parser.add_argument("--seed", type=int, default=1836914662)
    args = parser.parse_args()
    cases, parent, learned = native(args.chat.resolve(), args.check.resolve(), args.suite, args.seed)
    files = {f"competitor_{i}": str(path) for i, path in enumerate(args.competitor, 1)}
    choices = {name: runpy.run_path(path)["choose"] for name, path in files.items()}
    require(all(callable(fn) for fn in choices.values()), "invalid competitor")
    report = dict(seed=args.seed, suite=str(args.suite), competitors=files, overall={}, families={})
    for i, (family, case) in enumerate(cases):
        results = dict(parent=parent[i], learned=learned[i])
        for name, choose in choices.items():
            resolved, questions = replay(**case, choose=choose)
            results[name] = (resolved, questions, None)
        optimum = ceiling(**case)
        for stats in (report["overall"], report["families"].setdefault(family, {})):
            tally(stats, len(case["rows"]), optimum, results)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
