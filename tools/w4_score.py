#!/usr/bin/env python3
"""Step 5 (W4) scorer: reserved-row accuracy for a dataworld grouping rule.

Runs dataworld on a dataset directory, takes the grouping rule it prints,
and scores that rule on reserved rows that are not in the dataset directory
at all (~/workspace/pi-w4-locked/reserved.json, written by
pi-w4-locked/generate_reserved.py). Pi's code never names that path; only
this scorer reads it, and dataworld only reads its dataset directory.

The rule line dataworld prints is its own machine-readable encoding
(see dw_rule_line in dataworld.pi); this scorer re-implements the six rule
kinds independently of Pi's arithmetic.

Usage:
  python3 tools/w4_score.py --bin out/dataworld [--dataset DIR]
      [--reserved ~/workspace/pi-w4-locked/reserved.json]
"""
import argparse
import json
import os
import re
import subprocess
import sys

DEFAULT_RESERVED = os.path.expanduser("~/workspace/pi-w4-locked/reserved.json")
NAMES = ["a", "b", "c", "d"]


def predict(rule, row):
    kind = rule[0]
    if kind == "const":
        return rule[1]
    if kind == "threshold":
        _, feat, direction, bound = rule
        if direction == 1:
            return 1 if row[feat] >= bound else 0
        return 1 if row[feat] <= bound else 0
    if kind == "interval":
        _, feat, lo, hi = rule
        return 1 if lo <= row[feat] <= hi else 0
    if kind == "modulo":
        _, mask, modulus, residue = rule
        total = sum(row[i] for i in range(4) if (mask >> i) & 1)
        return 1 if total % modulus == residue else 0
    if kind == "conjunction":
        _, f1, lo, hi, f2, direction, bound = rule
        if not (lo <= row[f1] <= hi):
            return 0
        if direction == 1:
            return 1 if row[f2] >= bound else 0
        return 1 if row[f2] <= bound else 0
    if kind == "linear":
        _, w0, w1, w2, w3, threshold = rule
        score = w0 * row[0] + w1 * row[1] + w2 * row[2] + w3 * row[3]
        return 1 if score >= threshold else 0
    raise ValueError("unknown rule kind %r" % (kind,))


def parse_rule(line):
    toks = line.split()
    assert toks[0] == "rule", toks
    kind = toks[1]
    if kind == "const":
        return ("const", int(toks[2]))
    if kind == "threshold":
        return ("threshold", int(toks[2]), int(toks[3]), int(toks[4]))
    if kind == "interval":
        return ("interval", int(toks[2]), int(toks[3]), int(toks[4]))
    if kind == "modulo":
        return ("modulo", int(toks[2]), int(toks[3]), int(toks[4]))
    if kind == "conjunction":
        return ("conjunction", int(toks[2]), int(toks[3]), int(toks[4]),
                int(toks[5]), int(toks[6]), int(toks[7]))
    if kind == "linear":
        return ("linear", int(toks[2]), int(toks[3]), int(toks[4]),
                int(toks[5]), int(toks[6]))
    raise ValueError("unknown rule kind %r" % (kind,))


def rule_text(rule):
    kind = rule[0]
    if kind == "const":
        return "const %d" % rule[1]
    if kind == "threshold":
        op = ">=" if rule[2] == 1 else "<="
        return "threshold %s %s %d" % (NAMES[rule[1]], op, rule[3])
    if kind == "interval":
        return "interval %d <= %s <= %d" % (rule[2], NAMES[rule[1]], rule[3])
    if kind == "modulo":
        parts = [NAMES[i] for i in range(4) if (rule[1] >> i) & 1]
        return "modulo (%s) %% %d == %d" % (" + ".join(parts), rule[2], rule[3])
    if kind == "conjunction":
        op = ">=" if rule[5] == 1 else "<="
        return ("conjunction %d <= %s <= %d and %s %s %d"
                % (rule[2], NAMES[rule[1]], rule[3], NAMES[rule[4]], op, rule[6]))
    return ("linear %d*a + %d*b + %d*c + %d*d >= %d"
            % (rule[1], rule[2], rule[3], rule[4], rule[5]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--dataset", default="examples/native/data/w4a")
    ap.add_argument("--reserved", default=DEFAULT_RESERVED)
    args = ap.parse_args()

    with open(args.reserved) as f:
        locked = json.load(f)
    rows = locked["rows"]

    run = subprocess.run([args.bin, args.dataset], capture_output=True, text=True)
    out = run.stdout
    print(out, end="")
    if run.returncode != 0:
        print("dataworld failed rc=%d\n%s" % (run.returncode, run.stderr),
              file=sys.stderr)
        return 1

    m = re.search(r"^rule .*$", out, re.M)
    if not m:
        print("no rule line in dataworld output", file=sys.stderr)
        return 1
    rule = parse_rule(m.group(0))

    pages = re.search(r"^pages_read (\d+)/(\d+) rows_read (\d+) bytes_read (\d+)$",
                      out, re.M)
    train = re.search(r"^train_errors (\d+)/(\d+)$", out, re.M)

    correct = sum(1 for r in rows if predict(rule, r[:4]) == r[4])
    acc = correct / len(rows)
    print("reserved rows (locked, outside the repo): %d (seed %s, law %s)"
          % (len(rows), locked["seed"], locked["law"]))
    print("rule scored: %s" % rule_text(rule))
    if pages:
        print("pages read: %s/%s rows read: %s bytes read: %s" % pages.groups())
    if train:
        print("train errors: %s/%s" % train.groups())
    print("reserved correct: %d/%d  accuracy: %.4f" % (correct, len(rows), acc))
    ok = acc == 1.0
    print("VERDICT: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
