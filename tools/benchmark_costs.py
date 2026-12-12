"""Blind replay on generated resettable devices. No profile or locked test access.

Build chat.pi and procedurecheck.pi first. This evaluation owns the device
definitions and the hidden answers. Neither executable receives a family
name, test sequence or test output during learning. Run from the repository:

python3 tools/benchmark_costs.py out/chat out/procedurecheck --rounds 4
"""
import argparse
from collections import Counter
import hashlib
from itertools import product
import json
from pathlib import Path
import random
import re
import secrets
import shutil
import statistics
import subprocess
import tempfile
import time

CONTROLS = ("amber", "blue", "coral")
FAMILIES = ("fixed", "previous", "peak", "running", "wear", "interaction",
            "last_two", "switch_fee", "two_back", "double_peak")


def bill(kind, readings):
    """Reference devices described directly by their billing contracts."""
    total = 0
    for i, value in enumerate(readings):
        earlier = readings[:i]
        previous = earlier[-1] if i else 0
        peak = max(earlier, default=0)
        charge = {
            "fixed": value,
            "previous": value + previous,
            "peak": value + peak,
            "running": value + sum(earlier),
            "wear": value + i,
            "interaction": value * (1 + previous),
            "last_two": max(value, previous),
            "switch_fee": value + (7 if i and value != previous else 0),
            "two_back": value + (earlier[-2] if i >= 2 else 0),
            "double_peak": value + 2 * peak,
        }[kind]
        total += charge
    return total


def invoke(root, exe, *args, turns=()):
    start = time.perf_counter_ns()
    proc = subprocess.run([exe, *args], cwd=root, input="\n".join(turns)+"\n",
                          capture_output=True, text=True, timeout=60, check=True)
    return proc.stdout, (time.perf_counter_ns()-start)/1e6


def install(root, rng, family):
    folder = root/"examples/native/benches"
    folder.mkdir(parents=True)
    profile = root/".pi-profile"
    profile.mkdir()
    (profile/"active").write_text("1\n")
    (folder/"device.bench").write_text("reset a\na 0 amber b blue a coral a\nb 1 amber b blue a coral a\n")
    prices = dict(zip(CONTROLS, rng.sample(range(2,32),3)))
    training = [p for length in range(1,4) for p in product(CONTROLS,repeat=length)]
    training += rng.sample(list(product(CONTROLS, repeat=4)),5)
    rng.shuffle(training)
    rows = [f"{bill(family,[prices[e] for e in path])} {' '.join(path)}" for path in training]
    (folder/"device.meter").write_text("credits\n"+"\n".join(rows)+"\n")
    return prices


def evaluate(root, args, rng, family, index):
    # Keep the control and transfer arms completely separate. Only the
    # latter gets the same prior lift exercise, regardless of device family.
    prior = root/"prior"
    prior.mkdir()
    root = root/"alone"
    root.mkdir()
    prices = install(root, rng, family)
    reports = {}
    times = {}
    # Alternate the timing order. Both arms include process start, search,
    # and verification, with identical candidate and observation limits.
    order = ["fast","reference"]
    if index % 2:
        order.reverse()
    for mode in order + ["stateless"]:
        result, times[mode] = invoke(root, args.check, "costs","device",mode,"8192")
        reports[mode] = json.loads(result)
    if reports["fast"] != reports["reference"]:
        raise AssertionError("Optimized and reference searches diverged")
    run = reports["fast"]
    trained, _ = invoke(root,args.chat,turns=["Study costs for device"])
    if run["formula"] is not None and f'For each control add {run["formula"]}.' not in trained:
        raise AssertionError(trained)
    if run["record"]["status"] not in trained:
        raise AssertionError(trained)
    shutil.copytree(root/"examples",prior/"examples")
    (prior/".pi-profile").mkdir()
    (prior/".pi-profile/active").write_text("1\n")
    samples = Path(__file__).resolve().parents[1]/"examples/native/benches"
    for file in ("cargo-lift.bench","cargo-lift.meter"):
        shutil.copyfile(samples/file,prior/"examples/native/benches"/file)
    transfer,_ = invoke(prior,args.chat,turns=["Study costs for cargo lift","Study costs for device"])
    if "Verified the cost program" not in transfer:
        raise AssertionError(transfer)
    journals = [folder/".pi-profile/cost_device.state" for folder in (root,prior)]
    frozen = [journal.read_bytes() for journal in journals]
    # All evaluation inputs are longer than any trace in the simulator.
    # Draw them only after the learner has exited and its record is frozen.
    tests = [p for length in (5,6) for p in rng.sample(list(product(CONTROLS,repeat=length)),5)]
    questions = ["Imagine: Predict cost for device | "+" ".join(p) for p in tests]
    text,_ = invoke(root,args.chat,turns=questions)
    transfer_test,_ = invoke(prior,args.chat,turns=questions)
    if frozen != [journal.read_bytes() for journal in journals]:
        raise AssertionError("A test query modified the training record")
    outputs, transferred = text.splitlines(), transfer_test.splitlines()
    if len(outputs) != len(tests)+1 or len(transferred) != len(tests)+1:
        raise AssertionError((text,transfer_test))
    score = Counter(tests=len(tests),devices=1)
    score["stateless_admitted"] = int(reports["stateless"]["record"]["tree"] is not None)
    score["admitted"] = int(run["formula"] is not None)
    score["readings"] = len(run["samples"])
    for path,reply,after in zip(tests,outputs,transferred):
        xs = [prices[e] for e in path]
        actual = bill(family,xs)
        score["additive_correct"] += sum(xs) == actual
        if "need a verified meter program" in after:
            score["transfer_abstained"] += 1
        else:
            observed = re.fullmatch(r"Estimated cost (\d+) credits\.",after)
            if not observed:
                raise AssertionError(after)
            score["transfer_correct" if int(observed[1]) == actual else "transfer_wrong"] += 1
        if run["formula"] is None:
            if "need a verified meter program" not in reply:
                raise AssertionError(reply)
            score["abstained"] += 1
            continue
        match = re.fullmatch(r"Estimated cost (\d+) credits\.",reply)
        if match is None:
            raise AssertionError(reply)
        score["correct" if int(match[1]) == actual else "wrong"] += 1
    score["exact_devices"] = int(score["correct"] == len(tests))
    score["transfer_exact_devices"] = int(score["transfer_correct"] == len(tests))
    return score, times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chat",type=Path)
    parser.add_argument("check",type=Path)
    parser.add_argument("--rounds",type=int,default=4)
    parser.add_argument("--seed",type=int)
    args=parser.parse_args()
    args.chat,args.check=args.chat.resolve(),args.check.resolve()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    seed = secrets.randbits(32) if args.seed is None else args.seed
    rng = random.Random(seed)
    scores = {name:Counter() for name in FAMILIES}
    timing = []
    print(json.dumps({"seed":seed,"rounds":args.rounds,
                      "binaries":[hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.chat,args.check)]}),flush=True)
    for i,kind in enumerate(FAMILIES*args.rounds):
        with tempfile.TemporaryDirectory() as temp:
            row,times=evaluate(Path(temp),args,rng,kind,i)
        scores[kind].update(row)
        timing.append(times)
    print(json.dumps(scores,sort_keys=True))
    print(json.dumps(dict(sum(scores.values(),Counter())),sort_keys=True))
    print(json.dumps({"median_ms":{k:round(statistics.median(t[k] for t in timing),2)
                                  for k in ("fast","reference")},
                      "total_ms":{k:round(sum(t[k] for t in timing),2) for k in ("fast","reference")},
                      "paired_replays":len(timing),
                      "paired_speedup_median":round(statistics.median(t["reference"]/t["fast"] for t in timing),3)}))


if __name__ == "__main__":
    main()
