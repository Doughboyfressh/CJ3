"""Replay the Round 7 next-number transfer study with the native Mind driver.

The source check uses the same 62 recorded model answers used to fit last+1.
The subsequent transfer tasks have their own practice, validation and audit
splits of 16, 12 and 34 lists respectively.
"""
import argparse
import hashlib
import json
import os
import random
import subprocess
from pathlib import Path

from r7_scores import fresh_scores

HERE = Path(__file__).resolve().parent
REUSE = HERE.parent / "pi-mind-reuse"
BINARY = HERE.parents[2] / "out" / ("mind-reuse.exe" if os.name == "nt" else "mind-reuse")

# The eaten word: last element + 1, defined on 4-lists (null otherwise).
# Decoy: same shape, wrong constant (+2).
def import_word(decoy=False):
    c = "2" if decoy else "1"
    return f"L I ite == len p0 4 + last p0 {c} // 1 0\n"


def law(xs):
    return xs[-1] + 1


def task_answer(task, xs):
    if task == "reverse":
        return law(xs[::-1])
    if task == "sort":
        return law(sorted(xs))
    if task == "increment":
        return law([x + 1 for x in xs])
    if task == "checksum":
        return sum(xs) + law(xs)
    if task == "unrelated":
        return max(xs) - min(xs)
    raise ValueError(task)


def invoke(binary, *args):
    return subprocess.check_output([str(binary), *map(str, args)], text=True).strip()


def predictions(binary, lib, tree, domain, scratch):
    tree_path = scratch / "tree.json"
    tree_path.write_text(json.dumps(tree))
    lines = invoke(binary, "evaluate-inputs", lib, tree_path, scratch / "domain.json").splitlines()
    if len(lines) != len(domain) + 1 or lines[-1] != "done":
        raise RuntimeError("incomplete Pi domain audit")
    return [json.loads(line) for line in lines[:-1]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="fresh results directory")
    parser.add_argument("--binary", type=Path, default=BINARY, help="compiled mind-reuse.pi")
    args = parser.parse_args()
    binary = args.binary.resolve()
    proposal = json.loads((HERE / "r7_cold2.json").read_bytes())["nextnum_cold_synthesis"]["found"]
    if not proposal or proposal["program"] != "(last + 1)":
        raise ValueError("missing or changed next-number proposal")
    observed = json.loads((HERE / "r7_warm2.json").read_bytes())["nextnum_fresh_model"]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)

    libs = {}
    for name in ("true", "decoy"):
        source = output / f"import-{name}.txt"
        source.write_text(import_word(decoy=name == "decoy"))
        lib = output / f"library-{name}.txt"
        receipt = json.loads(invoke(binary, "prepare", REUSE / "heed-lessons.txt", source, lib))
        libs[name] = lib
        if name == "true":
            print("Heed word:", receipt[0], "imported word:", receipt[1], flush=True)

    # Check the serialized word, the saved outputs and the arithmetic separately.
    donor_tree = ["w", 1, [["v", "x"]]]
    domain = [[a, a + 1, a + 2, a + 3] for a in range(62)]
    (output / "domain.json").write_text(json.dumps(domain))
    check = predictions(binary, libs["true"], donor_tree, domain, output)
    scores = fresh_scores(observed["model_outputs"], [law(xs) for xs in domain], check)
    if scores["program_matches_model"] != len(domain) or scores["model_correct"] != len(domain):
        raise ValueError("word, saved model outputs and task law disagree")
    print("word matches all 62 saved next-number outputs", flush=True)

    tasks = ("reverse", "sort", "increment", "checksum", "unrelated")
    conditions = (("none", "true", "off", "off"), ("heed", "true", "on", "off"),
                  ("import", "true", "off", "on"), ("both", "true", "on", "on"),
                  ("wrong_word", "decoy", "on", "on"))
    records = []
    for index, task in enumerate(tasks):
        ordered = domain.copy()
        random.Random(10007 + index).shuffle(ordered)
        practice, validation = ordered[:16], ordered[16:28]
        shown = {tuple(x) for x in practice + validation}
        lesson_path = output / f"{task}-examples.json"
        lesson = [[[x, task_answer(task, x)] for x in part] for part in [practice, validation]]
        lesson_path.write_text(json.dumps(lesson))
        for arm, name, old, new in conditions:
            lib = libs[name]
            tree, effort, formula = json.loads(invoke(binary, "search", lib, lesson_path, old, new))
            row = dict(task=task, arm=arm, effort=effort, tree=tree, formula=formula,
                       audit_correct=None, audit_size=len(domain) - len(shown))
            if tree is not None:
                pred = predictions(binary, lib, tree, domain, output)
                row["audit_correct"] = sum(
                    y == task_answer(task, x)
                    for x, y in zip(domain, pred, strict=True) if tuple(x) not in shown)
            records.append(row)
            print(task, arm, formula, effort, row["audit_correct"], flush=True)
        (output / "results.json").write_text(json.dumps(records, indent=2) + "\n")
    if any(r["audit_correct"] not in (None, r["audit_size"]) for r in records):
        raise ValueError("audit mismatch")

    depth_check = []
    for arm, old, new in (("heed", "on", "off"), ("import", "off", "on"), ("both", "on", "on")):
        tree, effort, formula = json.loads(invoke(
            binary, "search", libs["true"], output / "increment-examples.json", old, new, 6))
        row = dict(arm=arm, effort=effort, tree=tree, formula=formula, full_correct=None)
        if tree is not None:
            pred = predictions(binary, libs["true"], tree, domain, output)
            row["full_correct"] = sum(
                y == task_answer("increment", x)
                for x, y in zip(domain, pred, strict=True))
        depth_check.append(row)
        print("size 6", arm, formula, effort, row["full_correct"], flush=True)
    (output / "depth-check.json").write_text(json.dumps(depth_check, indent=2) + "\n")

    curriculum = {}
    for flag in ("off", "on"):
        lines = invoke(binary, "curriculum", libs["true"], flag).splitlines()
        if lines[-1] != "done":
            raise RuntimeError("incomplete list curriculum")
        curriculum[flag] = [json.loads(line) for line in lines[:-1]]
    (output / "curriculum.json").write_text(json.dumps(curriculum, indent=2) + "\n")
    (output / "setup.json").write_text(json.dumps(dict(
        source_word="last+1 fitted to SmolLM-135M nextnum slice (starts 0..61, 62/62 saved outputs)",
        size=4, forward_cap=20000, training=16, validation=12, audit=34,
        library_sha256=hashlib.sha256(libs["true"].read_bytes()).hexdigest()), indent=2) + "\n")


if __name__ == "__main__":
    main()
