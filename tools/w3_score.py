#!/usr/bin/env python3
"""Step 1 (W3) scorer: reserved-setting accuracy for a generated world.

Reads the LOCKED law (~/workspace/pi-step1-locked/<name>.law) and a
transcript of Pi's chat session, and reports what Pi estimated for the
reserved settings Pi never probed.

Pi's code never reads the locked law; only this scorer does.

Chat transcript format: Pi prints one reply per turn. An estimate turn
prints a line starting "Estimated <n> <unit> from the assumptions."
The transcript is expected to contain the reserved questions in order
(7 first, then 11), so the estimates are matched in order.

It also counts probes from the "Measured ..." lines and from the
measurement cache file in the run profile (first line lists the
selected settings).

Usage:
  python3 tools/w3_score.py --name w3a --chat-out run-w3a/chat.txt \
      --profile run-w3a
"""
import argparse
import json
import os
from pathlib import Path
import re
import sys

if __package__:
    from .profile_checkpoint import CheckpointError, profile_active
else:
    from profile_checkpoint import CheckpointError, profile_active

LOCKED_DIR = os.path.expanduser("~/workspace/pi-step1-locked")


def cached_settings(root, name, locked):
    # Resolve chat_data relative to the supplied run, including offline copies.
    store = root / (".pi-profile" if profile_active(root) else "out")
    cache = store / f"measurement_{name}.measure.txt"
    if store.is_symlink() or cache.is_symlink():
        raise CheckpointError("The measurement cache must be local to the supplied run.")
    if not cache.is_file():
        return []
    first, _, table = cache.read_text().partition("\n")
    # A measurement cache belongs to one instrument table. Compare with
    # the locked trial itself, even if its original checkout no longer exists.
    lines = table.splitlines()
    if not lines or lines[0] != f'{locked["in_unit"]} | {locked["out_unit"]}':
        return []
    available = locked["available"]
    rows = {f"{key} {value}" for key, value in available.items()}
    if len(lines) - 1 != len(rows) or set(lines[1:]) != rows:
        return []
    return list(dict.fromkeys(key for key in first.split() if key in available))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--chat-out", required=True)
    ap.add_argument("--profile", required=True)
    args = ap.parse_args()

    with open(os.path.join(LOCKED_DIR, args.name + ".law")) as f:
        locked = json.load(f)
    with open(args.chat_out) as f:
        transcript = f.read()

    reserved = [int(k) for k in sorted(locked["reserved"], key=int)]
    expected = [locked["reserved"][str(x)] for x in reserved]
    out_unit = locked["out_unit"]

    # A missing unit is allowed in older transcripts. A different unit is
    # an invalid answer in that slot, even when the number happens to match.
    estimate = re.compile(r"Estimated (\d+)(?: %s)? from the assumptions\." % re.escape(out_unit))
    estimates = []
    for line in transcript.splitlines():
        if line.startswith("Estimated "):
            match = estimate.fullmatch(line)
            estimates.append(int(match.group(1)) if match else None)

    measured = re.findall(r"^Measured (\S+) ", transcript, re.M)
    try:
        selected = cached_settings(Path(args.profile), args.name, locked)
    except (CheckpointError, OSError, ValueError) as exc:
        ap.error(str(exc))
    model_lines = re.findall(r"^Model from .*?: (.*)\.$", transcript, re.M)
    no_model = ("These readings do not establish a model" in transcript
                or "do not establish a model" in transcript)

    print("world %s (seed %s, degree %s, breakpoint %s)"
          % (args.name, locked["seed"], locked["degree"], locked["breakpoint"]))
    print("reserved settings: %s" % reserved)
    print("locked answers:    %s" % expected)
    print("Pi estimates:      %s" % estimates)
    correct = sum(1 for e, a in zip(estimates, expected) if e == a)
    print("correct: %d/%d  accuracy: %.2f" % (correct, len(expected),
                                              correct / len(expected)))
    print("fitted law reported by Pi: %s" % (model_lines[-1] if model_lines else "NONE"))
    print("no-model reported: %s" % no_model)
    print("probes in transcript (Measured lines): %d %s" % (len(measured), measured))
    print("settings saved in Pi's cache: %d %s" % (len(selected), selected))
    print("probe budget per investigation: 12 (measure_investigate, existing code)")
    if len(estimates) == len(expected) and correct == len(expected):
        print("VERDICT: PASS")
        return 0
    print("VERDICT: FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
