"""Round 7 Mind-use: use the program eaten from SmolLM-135M in Pi's Mind.

Mirrors the user-supplied word-reuse package (~/workspace/pi-mind-reuse/run.py)
but with the word eaten from a REAL pretrained model: the nextnum slice
(last+1), cold-eaten via the round-5 probe-oracle route and verified 62/62
against SmolLM on starts 0..61. Transfer domain is exactly the certified
slice (starts 0..61, 62 four-lists); practice 16, validation 12, audit 34.
"""
import argparse
import hashlib
import json
import random
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REUSE = Path("/home/hatch/workspace/pi-mind-reuse")
BINARY = Path("/home/hatch/workspace/CJ3-reuse/out/r7-minduse")

# The eaten word: last element + 1, defined on 4-lists (null otherwise).
# Decoy: same shape, wrong constant (+2).
def import_word(decoy=False):
    c = "2" if decoy else "1"
    return f"L I ite == len p0 4 + last p0 {c} // 1 0\n"


def law(xs):
    # independent oracle: last element + 1 (the eaten program itself,
    # verified against SmolLM 62/62 on this domain in r7_warm2/r7_cold2)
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


def predictions(binary, lib, tree, limit, scratch):
    tree_path = scratch / "tree.json"
    tree_path.write_text(json.dumps(tree))
    lines = invoke(binary, "evaluate4", lib, tree_path, limit).splitlines()
    if lines[-1] != "done" or len(lines) != limit + 1:
        raise RuntimeError(f"incomplete Pi domain audit: {len(lines)} lines for limit {limit}")
    return [json.loads(line)[0] for line in lines[:-1]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="fresh results directory")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    binary = BINARY

    libs = {}
    for name in ("true", "decoy"):
        source = output / f"import-{name}.txt"
        source.write_text(import_word(decoy=name == "decoy"))
        lib = output / f"library-{name}.txt"
        receipt = json.loads(invoke(binary, "prepare", REUSE / "heed-lessons.txt", source, lib))
        libs[name] = lib
        if name == "true":
            print("Heed word:", receipt[0], "imported word:", receipt[1], flush=True)

    # check the imported word against the law on the whole certified domain
    donor_tree = ["w", 1, [["v", "x"]]]
    domain = [[a, a + 1, a + 2, a + 3] for a in range(62)]
    check = predictions(binary, libs["true"], donor_tree, 62, output)
    assert all(y == law(xs) for xs, y in zip(domain, check, strict=True)), "word != law on domain"
    print("word == law on all 62 domain lists", flush=True)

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
                pred = predictions(binary, lib, tree, 62, output)
                row["audit_correct"] = sum(
                    y == task_answer(task, x)
                    for x, y in zip(domain, pred, strict=True) if tuple(x) not in shown)
            records.append(row)
            print(task, arm, formula, effort, row["audit_correct"], flush=True)
        (output / "results.json").write_text(json.dumps(records, indent=2) + "\n")
    assert all(r["audit_correct"] in [None, r["audit_size"]] for r in records), "audit mismatch"

    depth_check = []
    for arm, old, new in (("heed", "on", "off"), ("import", "off", "on"), ("both", "on", "on")):
        tree, effort, formula = json.loads(invoke(
            binary, "search", libs["true"], output / "increment-examples.json", old, new, 6))
        row = dict(arm=arm, effort=effort, tree=tree, formula=formula, full_correct=None)
        if tree is not None:
            pred = predictions(binary, libs["true"], tree, 62, output)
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
        source_word="last+1 eaten from SmolLM-135M nextnum slice (starts 0..61, cold-verified 62/62)",
        size=4, forward_cap=20000, training=16, validation=12, audit=34,
        library_sha256=hashlib.sha256(libs["true"].read_bytes()).hexdigest()), indent=2) + "\n")


if __name__ == "__main__":
    main()
