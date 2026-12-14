"""Replay the Round 7 next-number transfer study with the native Mind driver.

The source check uses the same 62 recorded model answers used to fit last+1.
The subsequent transfer tasks have their own practice, validation and audit
splits of 16, 12 and 34 lists respectively.
"""
import argparse
from functools import partial
import json
import os
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
REUSE = HERE.parent / "pi-mind-reuse"
BINARY = HERE.parents[2] / "out" / ("mind-reuse.exe" if os.name == "nt" else "mind-reuse")

# The portable study directory has a hyphen in its name. Load both helpers
# by their paths without changing the calling interpreter's import search.
study = runpy.run_path(str(REUSE / "run.py"))
fresh_scores = runpy.run_path(str(HERE / "r7_scores.py"))["fresh_scores"]
invoke = study["invoke"]


# The eaten word: last element + 1, defined on 4-lists (null otherwise).
# Decoy: same shape, wrong constant (+2).
def import_word(decoy=False):
    c = "2" if decoy else "1"
    return f"L I ite == len p0 4 + last p0 {c} // 1 0\n"


def law(xs):
    return xs[-1] + 1


task_answer = partial(study["task_answer"], oracle=law)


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
    output = args.output.absolute()
    libs = study["prepare"](binary, output, import_word)

    # Check the serialized word, the saved outputs and the arithmetic separately.
    donor_tree = ["w", 1, [["v", "x"]]]
    domain = [[a, a + 1, a + 2, a + 3] for a in range(62)]
    (output / "domain.json").write_text(json.dumps(domain))
    check = predictions(binary, libs["true"], donor_tree, domain, output)
    scores = fresh_scores(observed["model_outputs"], [law(xs) for xs in domain], check)
    if scores["program_matches_model"] != len(domain) or scores["model_correct"] != len(domain):
        raise ValueError("word, saved model outputs and task law disagree")
    print("word matches all 62 saved next-number outputs", flush=True)

    study["run_study"](
        binary, output, libs, domain, task_answer,
        lambda lib, tree: predictions(binary, lib, tree, domain, output),
        dict(source_word="last+1 fitted to SmolLM-135M nextnum slice (starts 0..61, 62/62 saved outputs)"))


if __name__ == "__main__":
    main()
