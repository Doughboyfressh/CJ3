"""Run the paired Mind reuse test with a compiled mind-reuse.pi executable."""
import argparse
from functools import partial
import hashlib
import itertools
import json
import os
import random
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMMITMENT = HERE.parent / "pi-cold-interventions" / "frozen-interventions.json"


def verified_words(record, frozen):
    """Bind the imported word to the eight pre-audit proposals, without running a donor."""
    if hashlib.sha256(frozen).hexdigest() != record["source_sha256"]:
        raise ValueError("intervention commitment checksum mismatch")
    donors = json.loads(frozen)
    if set(donors) != {str(seed) for seed in range(2, 10)}:
        raise ValueError("expected intervention seeds 2 through 9")
    words = record["words"]
    if any(donor["words"] != words for donor in donors.values()):
        raise ValueError("imported words disagree with intervention commitment")
    return words


def prefix_word(words, *, decoy=False):
    # Bind a three-token call to a single list parameter, Mind's native input type.
    (u,v,d),(q,t,w,e) = words
    if decoy:
        t = (t + 1) % 11  # same signature, shape and training domain
    a, b, c = "head p0", "head tail p0", "last p0"
    h = f"% + + * {u} {a} * {v} {b} {d} 11"
    out = f"% + + + * * {q} {h} {h} * {t} {h} * {w} {c} {e} 11"
    # Mind propagates null for an undefined subexpression. Restrict search-time
    # use of both imported words to the range certified in the donor study.
    invalid = "// 1 0"
    guarded = f"ite == len p0 3 ite < minl p0 0 {invalid} ite < maxl p0 11 {out} {invalid} {invalid}"
    return "L I " + guarded + "\n"


def law(xs):
    # Independent task oracle in the original donor coordinate system.
    a,b,c = xs
    mid = (2*a+8*b+4) % 11
    return (7*mid**2 + 2*c + 5) % 11


# Keep the paired protocol with the portable modular study. The Round 7
# runner supplies its own domain, source checks, task law and decoy.
TASKS = ("reverse", "sort", "increment", "checksum", "unrelated")
ARMS = (("none", "true", "off", "off"), ("heed", "true", "on", "off"),
        ("import", "true", "off", "on"), ("both", "true", "on", "on"),
        ("wrong_word", "decoy", "on", "on"))
TRAIN, VALIDATE = 16, 12
SIZE, DEEPER = 4, 6


def task_answer(task, xs, oracle=law):
    if task == "reverse":
        return oracle(xs[::-1])
    if task == "sort":
        return oracle(sorted(xs))
    if task == "increment":
        return oracle(tuple(x + 1 for x in xs))
    if task == "checksum":
        return sum(xs) + oracle(xs)
    if task == "unrelated":
        return max(xs) - min(xs)
    raise ValueError(task)


def invoke(binary, *args):
    # Only explicit inputs cross the process boundary. An arm cannot inherit
    # the caller's profile, session token or workspace from a previous arm.
    command = [Path(binary).resolve(), *(a.resolve() if isinstance(a, Path) else str(a) for a in args)]
    env = {}
    if os.name == "nt":
        env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR") if k in os.environ}
    with tempfile.TemporaryDirectory(prefix="mind-transfer-") as work:
        return subprocess.check_output(command, cwd=work, env=env, stdin=subprocess.DEVNULL,
                                       text=True).strip()


def predictions(binary, lib, tree, limit, scratch):
    tree_path = scratch / "tree.json"
    tree_path.write_text(json.dumps(tree))
    lines = invoke(binary, "evaluate", lib, tree_path, limit).splitlines()
    if len(lines) != limit * limit + 1 or lines[-1] != "done":
        raise RuntimeError("incomplete Pi domain audit")
    rows = [json.loads(line) for line in lines[:-1]]
    if any(not isinstance(row, list) or len(row) != limit for row in rows):
        raise RuntimeError("incomplete Pi audit row")
    return [y for row in rows for y in row]


def write_report(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def prepare(binary, output, word):
    # A new subdirectory inside a live profile is still part of its history.
    for path in (output, output.resolve()):
        if {part.casefold() for part in path.parts} & {".pi-profile", ".pi-checkpoints"}:
            raise ValueError("choose a results directory outside managed Pi memory")
    output.mkdir(parents=True, exist_ok=False)
    libs = {}
    for name in ("true", "decoy"):
        source = output / f"import-{name}.txt"
        source.write_bytes(word(decoy=name == "decoy").encode())
        lib = output / f"library-{name}.txt"
        receipt = json.loads(invoke(binary, "prepare", HERE / "heed-lessons.txt", source, lib))
        libs[name] = lib
        if name == "true":
            print("Heed word:", receipt[0], "imported word:", receipt[1], flush=True)
    if libs["true"].read_bytes() == libs["decoy"].read_bytes():
        raise ValueError("the negative control must use a different word")
    return libs


def split_lesson(domain, index, answer):
    # Shuffle a copy so every arm receives the same examples and evaluation
    # keeps the original order of the domain. Never serialize audit labels.
    if len(domain) <= TRAIN + VALIDATE or len(set(domain)) != len(domain):
        raise ValueError("need distinct practice, validation and audit inputs")
    order = list(domain)
    random.Random(10007 + index).shuffle(order)
    shown = set(order[:TRAIN + VALIDATE])
    parts = (order[:TRAIN], order[TRAIN:TRAIN + VALIDATE])
    return [[[x, answer(x)] for x in part] for part in parts], shown


def audited_count(domain, predictions, answer, shown=()):
    count = 0
    for x, y in zip(domain, predictions, strict=True):
        if x in shown:
            continue
        if type(y) is not int or y != answer(x):
            raise ValueError("audit mismatch")
        count += 1
    return count


def curriculum(binary, lib):
    result = {}
    for flag in ("off", "on"):
        lines = invoke(binary, "curriculum", lib, flag).splitlines()
        if len(lines) < 2 or lines[-1] != "done":
            raise RuntimeError("incomplete list curriculum")
        result[flag] = [json.loads(line) for line in lines[:-1]]
    if [row[0] for row in result["off"]] != [row[0] for row in result["on"]]:
        raise ValueError("curriculum tasks differ across arms")
    return result


def run_study(binary, output, libs, domain, answer, predict, source):
    """Search the same examples in each arm, then score with the study's independent oracle."""
    domain = [tuple(x) for x in domain]

    def search(control, task, size, shown=()):
        arm, name, old, new = control
        lib = libs[name]
        lesson_path = output / f"{task}-examples.json"
        tree, effort, formula = json.loads(invoke(binary, "search", lib, lesson_path, old, new, size))
        correct = None
        if tree is not None:
            correct = audited_count(domain, predict(lib, tree), partial(answer, task), shown)
        return dict(arm=arm, effort=effort, tree=tree, formula=formula), correct

    records = []
    for index, task in enumerate(TASKS):
        lesson, shown = split_lesson(domain, index, partial(answer, task))
        lesson_path = output / f"{task}-examples.json"
        lesson_path.write_text(json.dumps(lesson))
        for control in ARMS:
            row, correct = search(control, task, SIZE, shown)
            records.append(dict(task=task, **row, audit_correct=correct, audit_size=len(domain) - len(shown)))
            print(task, row["arm"], row["formula"], row["effort"], correct, flush=True)
        write_report(output / "results.json", records)

    depth = []
    for control in ARMS:
        if control[0] not in ("heed", "import", "both"):
            continue
        row, correct = search(control, "increment", DEEPER)
        depth.append(dict(**row, full_correct=correct))
        print("size", DEEPER, row["arm"], row["formula"], row["effort"], correct, flush=True)
    write_report(output / "depth-check.json", depth)
    write_report(output / "curriculum.json", curriculum(binary, libs["true"]))
    write_report(output / "setup.json", dict(
        **source, size=SIZE, forward_cap=20000, training=TRAIN, validation=VALIDATE,
        audit=len(domain) - TRAIN - VALIDATE,
        library_sha256=hashlib.sha256(libs["true"].read_bytes()).hexdigest()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path, help="fresh results directory")
    parser.add_argument("--commitment", type=Path, default=COMMITMENT,
                        help="path to frozen-interventions.json for a standalone copy")
    args = parser.parse_args()
    binary, output = args.binary.resolve(), args.output.absolute()
    words = verified_words(json.loads((HERE / "frozen-words.json").read_bytes()),
                           args.commitment.read_bytes())
    libs = prepare(binary, output, lambda decoy: prefix_word(words, decoy=decoy))
    full = list(itertools.product(range(11), repeat=3))
    check = predictions(binary, libs["true"], ["w", 1, [["v", "x"]]], 11, output)
    audited_count(full, check, law)
    run_study(binary, output, libs, itertools.product(range(10), repeat=3), task_answer,
              lambda lib, tree: predictions(binary, lib, tree, 10, output),
              dict(source_word_agreements=len(full)))


if __name__ == "__main__":
    main()
