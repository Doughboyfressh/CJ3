#!/usr/bin/env python3
"""Step 4 (W2) scorer: bit-identical + cycles/bytes on locked held-out inputs.

Reads Pi's recorded choice from a practice-search transcript, then runs
chipworld in verify mode on the LOCKED held-out inputs
(~/workspace/pi-w2-locked/heldout.txt, written by tools/w2_generate.py).
Pi's code never names that path; this scorer passes it as an argument,
after the choice was made on practice inputs Pi generated itself.

Checks, independently of Pi's own arithmetic:
- every variant's reported bytes and cycles match the chip's documented
  bus accounting recomputed here from the variant name
  (per launch: weights once + vectors once + outputs once;
   cycles per launch = ceil(bytes/32));
- the chosen variant is exact on every held-out output element and its
  float32 bit patterns are identical to the reference's;
- reports the bit-identical pass rate over all variants Pi tried and
  the chosen variant's cycles/bytes against the naive reference.

Usage:
  python3 tools/w2_score.py --bin out/chipworld --search-out SEARCH.txt
"""
import argparse
import json
import os
import re
import subprocess
import sys

LOCKED_DIR = os.path.expanduser("~/workspace/pi-w2-locked")
K, N, NV = 32, 256, 8

VARIANT_RE = re.compile(
    r"^variant (\S+) cycles (\d+) bytes (\d+) exact (\d+)/(\d+) rc (-?\d+)$", re.M)
NAME_RE = re.compile(r"^(mvf32|mvq8)-g(\d+)-r(\d+)-s(\d+)(?:-q(\d+))?$")


def expected(name):
    """(cycles, bytes) from the chip's bus accounting, recomputed here."""
    m = NAME_RE.match(name)
    if not m:
        return None
    kernel, g, rows, split = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
    nc = N // split
    wbytes = rows * nc * 4 if kernel == "mvf32" else rows * (nc // 32) * 34
    per_launch = wbytes + g * nc * 8 + rows * g * 8
    launches = (NV // g) * (K // rows) * split
    return launches * ((per_launch + 31) // 32), launches * per_launch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--search-out", required=True)
    args = ap.parse_args()

    with open(os.path.join(LOCKED_DIR, "heldout.json")) as f:
        locked = json.load(f)
    with open(args.search_out) as f:
        search = f.read()
    m = re.search(r"^choice (\S+) cycles (\d+) bytes (\d+)$", search, re.M)
    if not m:
        print("no choice line in search transcript", file=sys.stderr)
        return 2
    choice, choice_cycles, choice_bytes = m.group(1), int(m.group(2)), int(m.group(3))

    run = subprocess.run([args.bin, "verify", locked["inputs_path"], choice],
                         capture_output=True, text=True)
    out = run.stdout
    print(out, end="")
    if run.returncode != 0:
        print("chipworld verify failed rc=%d\n%s" % (run.returncode, run.stderr),
              file=sys.stderr)
        return 1

    variants = {}
    accounting_ok = True
    for name, cycles, byt, exact, total, rc in VARIANT_RE.findall(out):
        cycles, byt, exact, total, rc = int(cycles), int(byt), int(exact), int(total), int(rc)
        variants[name] = (cycles, byt, exact, total, rc)
        exp = expected(name)
        if exp != (cycles, byt) or rc != 0:
            accounting_ok = False
            print("ACCOUNTING MISMATCH %s reported cycles=%d bytes=%d rc=%d expected %s"
                  % (name, cycles, byt, rc, exp))
    if not variants:
        print("no variant lines in verify output", file=sys.stderr)
        return 1

    bits = {}
    for line in out.splitlines():
        parts = line.split(" ")
        if len(parts) > 2 and parts[0] == "bits":
            bits[parts[1]] = parts[2:]
    ref_name = "mvf32-g1-r32-s1"
    ref = variants[ref_name]
    chosen = variants.get(choice)
    if chosen is None:
        print("chosen variant %s not in verify table" % choice, file=sys.stderr)
        return 1
    bits_identical = (choice in bits and ref_name in bits
                      and bits[choice] == bits[ref_name]
                      and len(bits[choice]) == NV * K)
    exact_variants = sum(1 for v in variants.values() if v[2] == v[3])

    print("held-out seed %d (locked), shapes k=%d n=%d nv=%d"
          % (locked["seed"], K, N, NV))
    print("choice from practice search: %s cycles %d bytes %d"
          % (choice, choice_cycles, choice_bytes))
    print("held-out reference %s: cycles %d bytes %d exact %d/%d"
          % (ref_name, ref[0], ref[1], ref[2], ref[3]))
    print("held-out chosen %s: cycles %d bytes %d exact %d/%d"
          % (choice, chosen[0], chosen[1], chosen[2], chosen[3]))
    print("cycles ratio naive/chosen: %.3f  bytes ratio: %.3f"
          % (ref[0] / chosen[0], ref[1] / chosen[1]))
    print("bit-identical (float32 bit patterns, %d outputs): %s"
          % (NV * K, bits_identical))
    print("bit-identical variants on held-out: %d/%d" % (exact_variants, len(variants)))
    print("bus accounting recomputed independently: %s"
          % ("ok for all variants" if accounting_ok else "MISMATCH"))
    ok = (accounting_ok and bits_identical and chosen[2] == chosen[3]
          and chosen[0] < ref[0] and chosen[1] < ref[1]
          and chosen[0] == choice_cycles and chosen[1] == choice_bytes)
    print("VERDICT: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
