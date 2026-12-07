#!/usr/bin/env python3
"""W3 end-to-end runner: generate a world, probe it in chat, score it.

  python3 tools/w3_run.py --seed 404 --name w3d --degree 2 \
      --in-unit turns --out-unit sparks

Steps (mirroring test.sh's scripted-chat block):
  1. tools/w3_generate.py writes the measurement table into the repo and
     the locked law outside it (~/workspace/pi-step1-locked/<name>.law).
  2. A fresh run directory is made (~/workspace/run-<name>/); the chat
     binary is built there and the repo's examples/ + out/pic are symlinked
     in, so the run cannot touch the user's live profile.
  3. One chat turn, "check the world <name>", is piped to ./chat; Pi
     probes the available settings itself and estimates reserved 7 and 11.
     The full transcript is kept as chat.txt in the run directory.
  4. tools/w3_score.py judges the reserved settings against the locked law.

Exit code is the scorer's (0 = PASS). The run directory is kept for audit.
"""
import argparse
import os
import shutil
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKSPACE = os.path.expanduser("~/workspace")


def run(cmd, cwd=None, inp=None, check=True):
    r = subprocess.run(cmd, cwd=cwd, input=inp, capture_output=True, text=True)
    if check and r.returncode != 0:
        print("FAILED: %s\n%s%s" % (" ".join(cmd), r.stdout, r.stderr),
              file=sys.stderr)
        sys.exit(1)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--degree", required=True)
    ap.add_argument("--breakpoint", action="store_true")
    ap.add_argument("--in-unit", required=True)
    ap.add_argument("--out-unit", required=True)
    args = ap.parse_args()

    gen = [sys.executable, "tools/w3_generate.py", "--force",
           "--seed", args.seed, "--name", args.name,
           "--degree", args.degree,
           "--in-unit", args.in_unit, "--out-unit", args.out_unit]
    if args.breakpoint:
        gen.append("--breakpoint")
    print("== generate: %s" % " ".join(gen))
    run(gen, cwd=REPO)

    rundir = os.path.join(WORKSPACE, "run-%s" % args.name)
    if os.path.exists(rundir):
        shutil.rmtree(rundir)
    os.makedirs(os.path.join(rundir, "out"))

    print("== build chat in %s" % rundir)
    run(["out/t_g2", "examples/native/chat.pi", os.path.join(rundir, "chat")],
        cwd=REPO)
    os.symlink(os.path.join(REPO, "examples"), os.path.join(rundir, "examples"))
    os.symlink(os.path.join(REPO, "out", "t_g2"), os.path.join(rundir, "out", "pic"))

    chat_txt = os.path.join(rundir, "chat.txt")
    print("== chat turn: check the world %s" % args.name)
    r = run(["./chat"], cwd=rundir,
            inp="check the world %s\n" % args.name, check=False)
    with open(chat_txt, "w") as f:
        f.write(r.stdout)
    print(r.stdout, end="")
    if r.returncode != 0:
        print("chat failed rc=%d\n%s" % (r.returncode, r.stderr), file=sys.stderr)
        return 1

    print("== score")
    sc = run([sys.executable, "tools/w3_score.py",
              "--name", args.name, "--chat-out", chat_txt,
              "--profile", rundir], cwd=REPO, check=False)
    print(sc.stdout, end="")
    if sc.stderr:
        print(sc.stderr, file=sys.stderr, end="")
    print("run directory kept: %s" % rundir)
    return sc.returncode


if __name__ == "__main__":
    sys.exit(main())
