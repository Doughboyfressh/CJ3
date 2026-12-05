#!/usr/bin/env python3
"""W1 corpus: Pi's own generated programs, compiled, failures recorded.

Sources (no teacher, nothing hand-written as a lesson):
  A. Mind expressions from examples/native/golden/mind.out -- the programs
     Pi's Mind generated in a full life (dreams, what it knows, and the
     never-practised programs it found with its learned words).
  B. Dream formulas: a small Pi harness (written to out/, not the repo)
     imports dreamlib.pi and prints the 50 dream targets dream.pi makes
     (same seed/alphabet), rendered as formulas the way investigate.pi
     renders them. The generation is Pi's; this tool only records it.
  C. Investigate: the existing investigate program, built and run in an
     isolated profile; its saved formula is one program.

Each expression is placed, exactly as Pi wrote it, in
    skill main() -> Any { let n = 3  let x = [1,2,3]  let g = [[1,2],[3,4]]
                          let e = 2  return <expr> }
(for dream/investigate formulas, x is the input: let x = 3).
Binding every input name Pi's Mind uses (n, x, g, e) means a compile
failure is about the expression itself, not about a missing wrapper name.
No correction is manufactured: there is no "fixed" version of any program
in the corpus, and langgrow treats each own program as its own event list,
so a later unrelated program that happens to compile is not diffed as if
it were a correction. (Diffing unrelated own programs does produce a
spurious support-2 rule -- "( w2 (" => "( 2 * sum (" -- which is why the
pairing must not be invented.)

Output: out/pi_own_programs.txt in the same record format langgrow
already reads from out/pi_compiles.txt:
    === ok            (or: === fail, then the compiler message lines)
    ---
    <program>
    === end
plus a summary on stdout (counts by langgrow signature).
"""
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
PIC = ROOT / "seed" / "pic"


def mind_expressions():
    text = (ROOT / "examples/native/golden/mind.out").read_text()
    exprs = []  # (source, expr)
    section = None
    for line in text.splitlines():
        if line.startswith("what Pi knows"):
            section = "knows"
            continue
        if line.startswith("never practised:"):
            section = "unseen"
            continue
        if line.startswith("never practised --"):
            section = None
            continue
        m = re.match(r"\s*dreams:\s*(.*)$", line)
        if m:
            for e in m.group(1).split(";"):
                e = e.strip()
                if e:
                    exprs.append(("mind-dream", e))
            continue
        if section == "knows":
            m = re.match(r"\s+.+?:\s+(.+)$", line)
            if m:
                exprs.append(("mind-knows", m.group(1).strip()))
        elif section == "unseen":
            m = re.match(r"\s+.+?:\s+without:\s+.*?\s+with:\s+(.+)$", line)
            if m and m.group(1).strip() != "not found":
                exprs.append(("mind-unseen-with-words", m.group(1).strip()))
    return exprs


DREAM_HARNESS = r'''
import "../examples/native/dreamlib.pi"
skill formula(model) -> Any {
  let expr = "x"
  for op in model {
    if op[0] == 0 { expr = "(" ++ expr ++ " + " ++ str(op[1]) ++ ")" }
    if op[0] == 1 { expr = "(" ++ expr ++ " * " ++ str(op[1]) ++ ")" }
    if op[0] == 2 { expr = "(" ++ expr ++ " * x)" }
    if op[0] == 3 { expr = "(" ++ expr ++ ")^2" }
  }
  return expr
}
skill main() -> Any {
  let alpha = alphabet()
  let seed = 12345
  let out = ""
  for d in range(0, 50) {
    let dt = dream_target(seed, alpha, 3)
    let seed = dt[1]
    let out = out ++ formula(dt[0]) ++ "\n"
  }
  return out
}
'''


def dream_expressions():
    OUT.mkdir(exist_ok=True)
    harness = OUT / "w1_dream_harness.pi"
    binary = OUT / "w1_dream_harness"
    harness.write_text(DREAM_HARNESS)
    r = subprocess.run([str(PIC), str(harness), str(binary)],
                       cwd=ROOT, capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise SystemExit(f"dream harness did not compile: {r.stdout} {r.stderr}")
    r = subprocess.run([str(binary)], cwd=ROOT, capture_output=True,
                       text=True, timeout=60)
    if r.returncode != 0:
        raise SystemExit(f"dream harness did not run: {r.stdout} {r.stderr}")
    return [("dream", e.strip()) for e in r.stdout.splitlines() if e.strip()]


def investigate_expression():
    binary = OUT / "w1_investigate"
    r = subprocess.run([str(PIC), "examples/native/investigate.pi", str(binary)],
                       cwd=ROOT, capture_output=True, text=True, timeout=180)
    if r.returncode != 0:
        raise SystemExit(f"investigate did not compile: {r.stdout} {r.stderr}")
    with tempfile.TemporaryDirectory() as td:
        # isolated profile: only examples/ is linked, fresh out/ inside td
        os.symlink(ROOT / "examples", Path(td) / "examples")
        (Path(td) / "out").mkdir()
        r = subprocess.run([str(binary)], cwd=td, capture_output=True,
                           text=True, timeout=60)
    m = re.search(r"Saved (.+) after checking", r.stdout)
    if not m:
        raise SystemExit(f"investigate saved no formula: {r.stdout} {r.stderr}")
    return [("investigate", m.group(1).strip())]


def wrap(source, expr):
    if source in ("dream", "investigate"):
        return f"skill main() -> Any {{\n  let x = 3\n  return {expr}\n}}\n"
    return ("skill main() -> Any {\n  let n = 3\n  let x = [1, 2, 3]\n"
            "  let g = [[1, 2], [3, 4]]\n  let e = 2\n"
            f"  return {expr}\n}}\n")


def signature(msg):
    """Mirror langgrow.pi gr_sig()."""
    m = msg
    k = m.find("pic: ")
    if k >= 0:
        m = m[k + 5:]
    m = m.splitlines()[0].split(" -- ")[0] if m else m
    g = m.find(" got ")
    if g >= 0:
        m = m[:g + 5] + "X"
    u = m.find("unknown function ")
    if u >= 0:
        m = m[:u + 17] + "X()"
    a = m.find(" (after")
    if a >= 0:
        m = m[:a]
    return m.strip()


def compile_one(code, td):
    src = Path(td) / "prog.pi"
    dst = Path(td) / "prog"
    src.write_text(code)
    if dst.exists():
        dst.unlink()
    r = subprocess.run([str(PIC), str(src), str(dst)], cwd=ROOT,
                       capture_output=True, text=True, timeout=60)
    if r.returncode == 0:
        return ""
    return (r.stdout + r.stderr).strip()


def main():
    corpus = mind_expressions() + dream_expressions() + investigate_expression()
    records = []
    by_source = Counter()
    ok_by_source = Counter()
    sigs = Counter()
    with tempfile.TemporaryDirectory() as td:
        for source, expr in corpus:
            code = wrap(source, expr)
            msg = compile_one(code, td)
            by_source[source] += 1
            if msg == "":
                ok_by_source[source] += 1
                records.append(f"=== ok\n---\n{code}=== end\n")
            else:
                sigs[signature(msg)] += 1
                records.append(f"=== fail\n{msg}\n---\n{code}=== end\n")
    OUT.mkdir(exist_ok=True)
    dest = OUT / "pi_own_programs.txt"
    dest.write_text("".join(records))
    total = len(corpus)
    ok = sum(ok_by_source.values())
    print(f"corpus: {total} Pi-generated programs, {ok} compiled, "
          f"{total - ok} compile failures ({(total - ok) / total:.1%} failure rate)")
    for source in sorted(by_source):
        print(f"  {source}: {ok_by_source[source]}/{by_source[source]} compiled")
    print("failure signatures (langgrow gr_sig):")
    for sig, n in sigs.most_common():
        print(f"  {n:4d}  {sig}")
    print(f"wrote {dest} ({dest.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
