"""Run the paired Mind reuse test with a compiled mind-reuse.pi executable."""
import argparse
import hashlib
import itertools
import json
import random
import subprocess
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


def task_answer(task, triple):

    if task == "reverse":
        return law(triple[::-1])
    if task == "sort":
        return law(sorted(triple))
    if task == "increment":
        return law(tuple(x+1 for x in triple))
    if task == "checksum":
        return sum(triple) + law(triple)
    if task == "unrelated":
        return max(triple) - min(triple)
    raise ValueError(task)


def invoke(binary, *args):
    return subprocess.check_output([str(binary), *map(str,args)], text=True).strip()


def predictions(binary, lib, tree, limit, scratch):
    tree_path = scratch/"tree.json"
    tree_path.write_text(json.dumps(tree))
    lines = invoke(binary,"evaluate",lib,tree_path,limit).splitlines()
    if lines[-1] != "done" or len(lines) != limit*limit+1:
        raise RuntimeError("incomplete Pi domain audit")
    return [y for line in lines[:-1] for y in json.loads(line)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path, help="fresh results directory")
    parser.add_argument("--commitment", type=Path, default=COMMITMENT,
                        help="path to frozen-interventions.json for a standalone copy")
    args = parser.parse_args()
    binary, output = args.binary.resolve(), args.output.resolve()
    words = verified_words(json.loads((HERE/"frozen-words.json").read_bytes()),
                           args.commitment.read_bytes())
    output.mkdir(parents=True,exist_ok=False)
    libs = {}
    for name in ("true","decoy"):
        source = output/f"import-{name}.txt"
        source.write_text(prefix_word(words,decoy=name=="decoy"))
        lib = output/f"library-{name}.txt"
        receipt = json.loads(invoke(binary,"prepare",HERE/"heed-lessons.txt",source,lib))
        libs[name] = lib
        if name == "true":
            print("Heed word:",receipt[0],flush=True)
    donor_tree = ["w",1,[["v","x"]]]
    full = list(itertools.product(range(11),repeat=3))
    check = predictions(binary,libs["true"],donor_tree,11,output)
    if not all(y == law(xs) for xs,y in zip(full,check,strict=True)):
        raise ValueError("imported word disagrees with independent arithmetic law")
    tasks = ("reverse","sort","increment","checksum","unrelated")
    conditions = (("none","true","off","off"),("heed","true","on","off"),
                  ("import","true","off","on"),("both","true","on","on"),
                  ("wrong_word","decoy","on","on"))
    records = []
    domain = list(itertools.product(range(10),repeat=3))
    for index, task in enumerate(tasks):
        ordered = domain.copy()
        random.Random(10007+index).shuffle(ordered)
        practice, validation = ordered[:16], ordered[16:28]
        shown = set(practice + validation)
        lesson_path = output/f"{task}-examples.json"
        lesson = [[[x,task_answer(task,x)] for x in part] for part in [practice,validation]]
        lesson_path.write_text(json.dumps(lesson))
        for arm,name,old,new in conditions:
            lib = libs[name]
            tree,effort,formula = json.loads(invoke(binary,"search",lib,lesson_path,old,new))
            row = dict(task=task,arm=arm,effort=effort,tree=tree,formula=formula,
                       audit_correct=None,audit_size=len(domain)-len(shown))
            if tree is not None:
                pred = predictions(binary,lib,tree,10,output)
                row["audit_correct"] = sum(y==task_answer(task,x) for x,y in zip(domain,pred,strict=True) if x not in shown)
            records.append(row)
            print(task,arm,formula,effort,row["audit_correct"],flush=True)
        (output/"results.json").write_text(json.dumps(records,indent=2)+"\n")
    if any(r["audit_correct"] not in [None,r["audit_size"]] for r in records):
        raise ValueError("audit mismatch")
    depth_check = []
    for arm,old,new in (("heed","on","off"),("import","off","on"),("both","on","on")):
        tree,effort,formula = json.loads(invoke(binary,"search",libs["true"],
            output/"increment-examples.json",old,new,6))
        row = dict(arm=arm, effort=effort, tree=tree, formula=formula, full_correct=None)
        if tree is not None:
            pred = predictions(binary, libs["true"], tree, 10, output)
            row["full_correct"] = sum(y==task_answer("increment",x)
                                       for x,y in zip(domain,pred,strict=True))
        depth_check.append(row)
        print("size 6",arm,formula,effort,row["full_correct"],flush=True)
    (output/"depth-check.json").write_text(json.dumps(depth_check,indent=2)+"\n")
    curriculum = {}
    for flag in ("off","on"):
        lines = invoke(binary,"curriculum",libs["true"],flag).splitlines()
        if lines[-1] != "done":
            raise RuntimeError("incomplete list curriculum")
        curriculum[flag] = [json.loads(line) for line in lines[:-1]]
    (output/"curriculum.json").write_text(json.dumps(curriculum,indent=2)+"\n")
    (output/"setup.json").write_text(json.dumps(dict(source_word_agreements=len(full),
        size=4,forward_cap=20000,training=16,validation=12,audit=972,
        library_sha256=hashlib.sha256(libs["true"].read_bytes()).hexdigest()),indent=2)+"\n")


if __name__ == "__main__":
    main()
