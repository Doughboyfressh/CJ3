#!/usr/bin/env python3
"""The chipworld proof: chat drives the modeled Softwell chip exactly as a
standalone run does (pi-softwell-bridge-design.md section 3).

  python3 tools/chipworld-proof.py [--keep]

Part 1 -- chat drives the same program as standalone: the `run chipworld`
reply (trimmed) must be byte-identical to ./out/t_chipworld output.
Part 2 -- the verify form, on the fixed committed fixture
(examples/native/golden/chipworld-inputs.txt), with and without a variant:
byte-identical after trim, including the `bits ...` lines.
Acceptance -- one scripted ./pi session (check the chip, run chipworld,
verify, verify+variant, negative path check, run the chip search as a job,
what's running?, what did you learn?): the seven conditions of design
section 5.2. The job turn is driven interactively (lines are written with
delays) so the chipsearch job has time to finish before it is polled.

The proof runs in an isolated directory (~/workspace/run-chipworld-proof/),
following the tools/w3_run.py pattern: the repo's examples/, src/ and out/pic are
symlinked in, so the run cannot touch the live profile. Exit code 0 = PASS
on every check, 1 = any FAIL. The run directory is kept for audit.
"""
import glob
import os
import re
import shutil
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKSPACE = os.path.expanduser("~/workspace")
RUNDIR = os.path.join(WORKSPACE, "run-chipworld-proof")
FIXTURE = "examples/native/golden/chipworld-inputs.txt"
VARIANT = "mvq8-g8-r32-s1-q127"

PASS = []
FAIL = []


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    print("%s %s%s" % ("PASS" if ok else "FAIL", name,
                       (" -- " + detail) if detail and not ok else ""))


def run(cmd, cwd=None, inp=None, timeout=300):
    r = subprocess.run(cmd, cwd=cwd, input=inp, capture_output=True,
                       text=True, timeout=timeout)
    return r


def standalone(args):
    """Build the current chipworld with out/pic and run it standalone."""
    exe = os.path.join(REPO, "out", "t_chipworld")
    r = run([os.path.join(REPO, "out", "pic"),
             "examples/native/chipworld.pi", exe], cwd=REPO)
    if r.returncode != 0 or not os.path.isfile(exe):
        print("FAILED to build t_chipworld:\n%s%s" % (r.stdout, r.stderr))
        sys.exit(1)
    r = run([exe] + args, cwd=REPO)
    if r.returncode != 0:
        print("FAILED standalone chipworld %s:\n%s%s"
              % (args, r.stdout, r.stderr))
        sys.exit(1)
    return r.stdout


def chat_session(lines, wait_at=None):
    """Run one ./chat session in RUNDIR, feeding lines (one per turn).

    Lines are written one at a time with a short pause, so a spawned job
    keeps running between turns. When wait_at is set, lines before that
    index are sent, the script then polls the chipsearch job log until the
    chip-choice line appears (or the timeout), and only then sends the
    remaining lines -- so a job spawned early in the session is finished
    before it is polled. Returns the full transcript text.
    """
    chat = os.path.join(RUNDIR, "chat")
    p = subprocess.Popen([chat], cwd=RUNDIR, stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, bufsize=1)
    try:
        def send(line):
            p.stdin.write(line + "\n")
            p.stdin.flush()
            time.sleep(1.0)

        def wait_for_job():
            deadline = time.time() + 240
            done = False
            while time.time() < deadline:
                for log in glob.glob(os.path.join(RUNDIR, "out",
                                                 "chat-job-*-1.log")):
                    with open(log, errors="replace") as f:
                        if "chip-choice " in f.read():
                            done = True
                if done:
                    break
                time.sleep(2.0)
            if not done:
                print("note: chipsearch job log did not show chip-choice "
                      "within 240s")

        for i, line in enumerate(lines):
            if wait_at is not None and i == wait_at:
                wait_for_job()
            send(line)
        p.stdin.close()
        out = p.stdout.read()
        p.wait(timeout=60)
    finally:
        if p.poll() is None:
            p.kill()
    return out


def reply_block(transcript):
    """The reply of a one-command session: every line but the Goodbye line."""
    lines = transcript.strip("\n").split("\n")
    if lines and lines[-1].startswith("Goodbye."):
        lines = lines[:-1]
    return "\n".join(lines)


def main():
    keep = "--keep" in sys.argv
    if os.path.isdir(RUNDIR) and not keep:
        shutil.rmtree(RUNDIR)
    os.makedirs(os.path.join(RUNDIR, "out"), exist_ok=True)
    for folder in ("examples", "src"):
        if not os.path.islink(os.path.join(RUNDIR, folder)):
            os.symlink(os.path.join(REPO, folder), os.path.join(RUNDIR, folder))
    if not os.path.islink(os.path.join(RUNDIR, "out", "pic")):
        os.symlink(os.path.join(REPO, "out", "pic"),
                   os.path.join(RUNDIR, "out", "pic"))
    chat = os.path.join(RUNDIR, "chat")
    if not os.path.isfile(chat):
        r = run([os.path.join(REPO, "out", "pic"),
                 "examples/native/chat.pi", chat], cwd=RUNDIR)
        if r.returncode != 0 or not os.path.isfile(chat):
            print("FAILED to build chat:\n%s%s" % (r.stdout, r.stderr))
            sys.exit(1)

    # --- Part 1: practice run, standalone vs chat ---
    sa_practice = standalone([])
    t = chat_session(["run chipworld"])
    chat_practice = reply_block(t)
    check("part1 practice byte-identical",
          chat_practice.strip() == sa_practice.strip())
    with open(os.path.join(RUNDIR, "transcript-practice.txt"), "w") as f:
        f.write(t)
    m = re.search(r"^choice (\S+) cycles (\d+) bytes (\d+)$",
                  chat_practice, re.M)
    check("part1 choice is exact 256/256",
          m is not None and "exact 256/256" in chat_practice
          and re.search(r"^variant %s .* exact 256/256 rc 0$"
                        % re.escape(m.group(1)), chat_practice, re.M)
          is not None)

    # --- Part 2: verify form, standalone vs chat ---
    sa_verify = standalone(["verify", FIXTURE])
    t = chat_session(["run chipworld verify golden/chipworld-inputs.txt"])
    chat_verify = reply_block(t)
    check("part2 verify byte-identical",
          chat_verify.strip() == sa_verify.strip())
    check("part2 verify has bits line",
          re.search(r"^bits mvf32-g1-r32-s1( \d+){256}$",
                    chat_verify, re.M) is not None)
    with open(os.path.join(RUNDIR, "transcript-verify.txt"), "w") as f:
        f.write(t)
    sa_verify_var = standalone(["verify", FIXTURE, VARIANT])
    t = chat_session(["run chipworld verify golden/chipworld-inputs.txt "
                      + VARIANT])
    chat_verify_var = reply_block(t)
    check("part2 verify+variant byte-identical",
          chat_verify_var.strip() == sa_verify_var.strip())
    check("part2 verify+variant has variant bits line",
          re.search(r"^bits %s( \d+){256}$" % re.escape(VARIANT),
                    chat_verify_var, re.M) is not None)
    with open(os.path.join(RUNDIR, "transcript-verify-variant.txt"),
              "w") as f:
        f.write(t)

    # --- Acceptance transcript, one session ---
    t = chat_session([
        "check the chip",
        "run chipworld",
        "run chipworld verify golden/chipworld-inputs.txt",
        "run the chip search",
        "what's running?",
        "what did you learn?",
    ], wait_at=4)
    with open(os.path.join(RUNDIR, "transcript-acceptance.txt"),
              "w") as f:
        f.write(t)
    m = re.search(r"^chip: RAM 536870912 bytes, SSD 1073741824 bytes, page 4096 "
                  r"bytes, bus 32 bytes, SMs 256\. clock \d+, bus \d+, "
                  r"gpu-wait \d+\.$", t, re.M)
    check("accept check the chip line", m is not None)
    check("accept run chipworld byte-identical",
          reply_block(chat_session(["run chipworld"])).strip()
          == sa_practice.strip())
    check("accept negative path rejected",
          "Chipworld verify path rejected: /etc/passwd is outside "
          ".pi-profile/, out/, and the committed golden fixtures."
          in chat_session(["run chipworld verify /etc/passwd"]))
    # job_summary indents every kept line with two spaces.
    sets = re.findall(r"^\s*chip-set \d+ choice (\S+) cycles (\d+) bytes "
                      r"(\d+) exact-variants (\d+)/19$", t, re.M)
    check("accept chip search: 8 sets, every choice exact",
          len(sets) == 8 and all(s[0] != "none" for s in sets),
          "sets=%d" % len(sets))
    m = re.search(r"^\s*chip-choice (\S+) wins (\d+)/8 sets; cycles (\d+) "
                  r"bytes (\d+)$", t, re.M)
    check("accept chip-choice summary in report", m is not None
          and "job 1 (chipsearch): done" in t)
    check("accept what's running shows the job",
          re.search(r"^job 1 \| chipsearch \| 8 \| .* \| log "
                    r"out/chat-job-\d+-1\.log$", t, re.M) is not None)
    tables = os.path.join(RUNDIR, "out", "chipsearch-1.txt")
    ok_tables = os.path.isfile(tables)
    exact_choices = False
    if ok_tables:
        with open(tables) as f:
            tlines = f.read().strip("\n").split("\n")
        ok_tables = len(tlines) == 8 * 22
        if ok_tables:
            # Each 22-line set block ends with its choice line; the named
            # variant's own line in the same block must read exact 256/256
            # (a choice is only ever picked among exact variants).
            exact_choices = True
            for s in range(8):
                block = tlines[s * 22:(s + 1) * 22]
                m = re.match(r"^choice (\S+) cycles", block[20])
                if m is None:
                    exact_choices = False
                    break
                name = m.group(1)
                if not any(re.match(r"^variant %s .* exact 256/256 rc 0$"
                                    % re.escape(name), ln)
                           for ln in block[:19]):
                    exact_choices = False
                    break
    check("accept chipsearch tables file (8x22 lines)", ok_tables)
    check("accept every set choice exact 256/256 in tables",
          exact_choices)

    print("chipworld proof: %d PASS, %d FAIL"
          % (len(PASS), len(FAIL)))
    if FAIL:
        for name in FAIL:
            print("  FAILED: " + name)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
