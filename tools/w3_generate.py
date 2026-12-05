#!/usr/bin/env python3
"""Step 1 (W3) generator: one generated instrument world.

Picks a hidden polynomial law (degree <= 3, with an optional breakpoint),
writes a measurement table for Pi, and keeps the law LOCKED.

Lock:
- The table `examples/native/measurements/<name>.measure` holds only
  (setting, output) pairs for the AVAILABLE settings. Reserved settings
  (7 and 11, mirroring press.measure) are omitted entirely.
- The law itself is written ONLY to ~/workspace/pi-step1-locked/<name>.law,
  outside the checkout. No Pi code reads that path (verify with:
  grep -rn "pi-step1-locked" src examples --include="*.pi"  -> no hits).
- The generator seed is separate from every seed Pi's learner uses
  (Pi's investigate uses 12345; Mind uses its own genome seeds).
- Pi is scored by tools/w3_score.py, which reads the locked law.
  Pi's code never opens the locked file.

Usage:
  python3 tools/w3_generate.py --seed 101 --name w3a --degree 2 \
      --in-unit spins --out-unit flashes
  python3 tools/w3_generate.py --seed 202 --name w3b --degree 3 \
      --in-unit beats --out-unit glows
  python3 tools/w3_generate.py --seed 303 --name w3c --degree 2 --breakpoint \
      --in-unit turns --out-unit sparks

A run is reproducible from (seed, name, degree, breakpoint, units).
"""
import argparse
import json
import os
import random
import sys
from fractions import Fraction

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCKED_DIR = os.path.expanduser("~/workspace/pi-step1-locked")
AVAILABLE = [1, 2, 3, 4, 5, 6, 8, 9, 10, 12]
RESERVED = [7, 11]


def poly(coeffs, x):
    # coeffs low-to-high: c0 + c1*x + c2*x^2 + ...
    v = 0
    for c in reversed(coeffs):
        v = v * x + c
    return v


def fits_degree3(points):
    """True if some degree<=3 polynomial fits every point exactly."""
    xs = [p[0] for p in points]
    ys = [Fraction(p[1]) for p in points]
    # Lagrange interpolate through the first 4 points, check the rest.
    def interp(x):
        total = Fraction(0)
        for i in range(4):
            term = ys[i]
            for j in range(4):
                if i != j:
                    term *= Fraction(x - xs[j], xs[i] - xs[j])
            total += term
        return total
    return all(interp(x) == Fraction(y) for x, y in points)


def pick_coeffs(rng, degree):
    # Small integer coefficients; leading coefficient nonzero.
    coeffs = []
    for d in range(degree + 1):
        if d == degree:
            coeffs.append(rng.choice([1, 2]) if degree > 0 else rng.choice([1, 2, 3]))
        elif d == 0:
            coeffs.append(rng.randint(0, 3))
        else:
            coeffs.append(rng.randint(-1, 4))
    return coeffs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--degree", type=int, default=2, choices=[1, 2, 3])
    ap.add_argument("--breakpoint", action="store_true")
    ap.add_argument("--in-unit", required=True)
    ap.add_argument("--out-unit", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if not args.name.replace("_", "").replace("-", "").isalnum():
        print("name must be alphanumeric/_/-", file=sys.stderr)
        return 2

    measure_path = os.path.join(REPO, "examples/native/measurements",
                                args.name + ".measure")
    locked_path = os.path.join(LOCKED_DIR, args.name + ".law")
    if (os.path.exists(measure_path) or os.path.exists(locked_path)) and not args.force:
        print("refusing to overwrite existing world %s (use --force)" % args.name,
              file=sys.stderr)
        return 2

    rng = random.Random(args.seed)
    # Keep drawing until the law is valid on 1..12 and, for the breakpoint
    # case, no single degree<=3 polynomial fits the available points.
    for _attempt in range(200):
        coeffs = pick_coeffs(rng, args.degree)
        bp = None
        coeffs2 = None
        if args.breakpoint:
            bp = rng.randint(5, 8)
            coeffs2 = pick_coeffs(rng, args.degree)
            if coeffs2 == coeffs:
                continue

        def law(x):
            if args.breakpoint and x >= bp:
                return poly(coeffs2, x)
            return poly(coeffs, x)

        xs = list(range(1, 13))
        ys = [law(x) for x in xs]
        if any(y < 0 for y in ys) or any(y > 5000 for y in ys):
            continue
        if len(set(ys)) < 8:
            continue
        points = [(x, law(x)) for x in AVAILABLE]
        if args.breakpoint and fits_degree3(points):
            continue  # breakpoint must actually break a single polynomial
        break
    else:
        print("could not draw a valid law in 200 attempts", file=sys.stderr)
        return 1

    os.makedirs(os.path.dirname(measure_path), exist_ok=True)
    os.makedirs(LOCKED_DIR, exist_ok=True)
    with open(measure_path, "w") as f:
        f.write("%s | %s\n" % (args.in_unit, args.out_unit))
        for x in AVAILABLE:
            f.write("%d %d\n" % (x, law(x)))
    locked = {
        "name": args.name,
        "seed": args.seed,
        "degree": args.degree,
        "breakpoint": bp,
        "coeffs": coeffs,
        "coeffs_after_breakpoint": coeffs2,
        "in_unit": args.in_unit,
        "out_unit": args.out_unit,
        "available": {str(x): law(x) for x in AVAILABLE},
        "reserved": {str(x): law(x) for x in RESERVED},
        "table_path": measure_path,
    }
    with open(locked_path, "w") as f:
        json.dump(locked, f, indent=2, sort_keys=True)

    def show(cs):
        terms = []
        for d, c in enumerate(cs):
            if c == 0:
                continue
            if d == 0:
                terms.append(str(c))
            elif d == 1:
                terms.append("%dx" % c)
            else:
                terms.append("%dx^%d" % (c, d))
        return " + ".join(terms) if terms else "0"

    print("world %s (seed %d)" % (args.name, args.seed))
    print("law: y = %s" % show(coeffs))
    if args.breakpoint:
        print("breakpoint at x >= %d: y = %s" % (bp, show(coeffs2)))
    print("reserved: %s" % {x: law(x) for x in RESERVED})
    print("table: %s" % measure_path)
    print("locked law: %s" % locked_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
