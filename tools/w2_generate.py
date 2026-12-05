#!/usr/bin/env python3
"""Step 4 (W2) generator: locked held-out inputs for the chip world.

Writes held-out W/X inputs for chipworld's fixed kernel task (k=32 rows,
n=256, nv=8 vectors) ONLY to ~/workspace/pi-w2-locked/, outside the
checkout. No Pi code reads that path (verify with:
  grep -rn "pi-w2-locked" src examples softwell --include="*.pi"  -> no hits).
Pi's search (examples/native/chipworld.pi) generates its own practice
inputs from its own seed; this generator's seed is separate, and the
held-out range ([-2, 2]) is wider than Pi's practice range ([-1, 1]).
Only tools/w2_score.py reads the locked inputs, after Pi's choice is
recorded from the practice search.

Usage:
  python3 tools/w2_generate.py --seed 777
"""
import argparse
import json
import os
import random
import sys

LOCKED_DIR = os.path.expanduser("~/workspace/pi-w2-locked")
K, N, NV = 32, 256, 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    txt_path = os.path.join(LOCKED_DIR, "heldout.txt")
    json_path = os.path.join(LOCKED_DIR, "heldout.json")
    if (os.path.exists(txt_path) or os.path.exists(json_path)) and not args.force:
        print("refusing to overwrite locked held-out inputs (use --force)",
              file=sys.stderr)
        return 2

    rng = random.Random(args.seed)
    weights = [rng.randint(-2000, 2000) / 1000.0 for _ in range(K * N)]
    inputs = [rng.randint(-2000, 2000) / 1000.0 for _ in range(NV * N)]

    os.makedirs(LOCKED_DIR, exist_ok=True)
    with open(txt_path, "w") as f:
        f.write("%d %d %d\n" % (K, N, NV))
        for i in range(0, len(weights), N):
            f.write(" ".join("%.3f" % v for v in weights[i:i + N]) + "\n")
        for i in range(0, len(inputs), N):
            f.write(" ".join("%.3f" % v for v in inputs[i:i + N]) + "\n")
    with open(json_path, "w") as f:
        json.dump({"seed": args.seed, "k": K, "n": N, "nv": NV,
                   "range": [-2, 2], "inputs_path": txt_path},
                  f, indent=2, sort_keys=True)
    print("held-out inputs: %s (seed %d, k=%d n=%d nv=%d)"
          % (txt_path, args.seed, K, N, NV))
    return 0


if __name__ == "__main__":
    sys.exit(main())
