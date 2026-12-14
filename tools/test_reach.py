"""Compile direct-call policies with a supplied pic in isolated checkouts."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

from check_integration import DEFINITIONS, DIRECT_OWNERS


ROOT = Path(__file__).resolve().parents[1]
HOST = "windows" if os.name == "nt" else "linux"
COMPILER = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" else None
RAW = "skill raw(x) -> Any { return x + 1 }\n"
RULE = "reach { direct raw from checked helper }\n"
MAIN = "skill main() -> Any { return 42 }\n"


@unittest.skipUnless(COMPILER, "supply a native compiler")
class DirectReach(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "out").mkdir()
        native = self.root / "examples/native"
        native.mkdir(parents=True)
        shutil.copy2(ROOT / "examples/native/rt.pi", native)

    def compile(self, source, target, *, reject=False, cache=False, wrapper=False):
        (self.root / "case.pi").write_text(source)
        image = "out/probe.exe" if target == "windows" else "out/probe"
        path = self.root / image
        path.unlink(missing_ok=True)
        cmd = [COMPILER, "case.pi", image, target]
        if cache:
            cmd.append("--cache")
        run = subprocess.run(cmd, cwd=self.root, text=True, capture_output=True, timeout=90)
        detail = run.stdout + run.stderr
        if reject:
            self.assertNotEqual(run.returncode, 0, source)
            self.assertFalse(path.exists(), source)
            # Suppressing the generated wrapper altogether is also safe.
            if wrapper and "unknown function __ref_raw" in detail:
                return
            self.assertIn("reach", detail.lower(), source + detail)
            return
        self.assertEqual(run.returncode, 0, detail)
        self.assertGreater(path.stat().st_size, 0)
        if target == HOST:
            result = subprocess.run([path], cwd=self.root, text=True, capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(result.stdout.strip(), "42")
        return run.stdout.strip()

    def test_owners_and_cross_targets(self):
        source = RAW + """
skill checked(x) -> Any { return raw(x) }
skill helper(x) -> Any { return raw(checked(x)) }
skill main() -> Any { return helper(40) }
""" + RULE
        for target in ("linux", "windows", "softwell"):
            with self.subTest(target=target):
                self.compile(source, target)
                bypass = source.replace("helper(40)", "raw(41)")
                self.compile(bypass, target, reject=True)

    def test_each_production_rule_blocks_an_alias_inside_a_permitted_caller(self):
        # Compile the actual declaration with a small stand-in so a rejected
        # alias cannot be mistaken for a missing module or a signature error.
        for target, owners in DIRECT_OWNERS.items():
            with self.subTest(target=target):
                text = (ROOT / DEFINITIONS[target]).read_text(encoding="utf-8")
                rule = re.search(r"reach\s*\{\s*direct\s+" + target + r"\s+from\s+[^}]+}", text)
                self.assertIsNotNone(rule)
                owner = sorted(owners)[0]
                source = rule[0] + f"\nskill {target}(x) -> Any {{ return x }}\n"
                source += f"skill {owner}() -> Any {{ return {target}(42) }}\n"
                if owner != "main":
                    source += f"skill main() -> Any {{ return {owner}() }}"
                self.compile(source, "softwell")
                bypass = source.replace(f"return {target}(42)", f"let other = {target} return other(42)")
                self.compile(bypass, "softwell", reject=True)

    def test_shared_declarations_and_unrelated_reach(self):
        common = 'reach { folders "out" "examples" }\n' + RULE + RAW
        self.compile(common + MAIN, "softwell")
        self.compile(common + """
# Raw skill names in ordinary text and comments are not references.
skill checked() -> Any { return raw(41) }
skill main() -> Any { let text = "raw" return checked() }
""", HOST)
        self.compile(RAW + "skill main() -> Any { let f = raw return f(41) }", HOST)

    def test_comprehension_helpers_cannot_be_guard_targets(self):
        # The compiler inserts all three calls without naming them in main.
        source = "skill main() -> Any { return [x+y for x in [41] if x > 0 for y in [1]][0] }"
        self.compile(source, HOST)
        for name in ("map", "filter", "reduce"):
            with self.subTest(name=name):
                policy = "reach { direct " + name + " from checked }\n"
                self.compile(policy + source, HOST, reject=True)

    def test_variables_can_shadow_values_but_not_named_calls(self):
        source = RULE + RAW + """
skill identity(raw) -> Any { return raw }
skill main() -> Any {
  let raw = 40
  let capture = () => raw + 1
  let increment = (raw) => raw + 1
  return increment(identity(capture()))
}
"""
        self.compile(source, HOST)
        self.compile(source.replace("return raw }", "return raw(41) }"), HOST, reject=True)

    def test_unauthorized_calls_in_declarations_and_nested_expressions(self):
        for body in ("do raw(1)", "if false { return raw(1) }", "while raw(0) { return 0 }",
                     "let x = 41 return x.raw()", "return [1, raw(2)][0]"):
            with self.subTest(body=body):
                source = RULE + RAW + "skill unrelated() -> Any { " + body + " }\n" + MAIN
                self.compile(source, "softwell", reject=True)

    def test_owners_cannot_export_or_capture_the_target(self):
        for body in ("let f = raw return f(1)", "return raw", 'return {"call": raw}',
                     "return [raw]", "return map([1], raw)", "return () => raw(1)",
                     "return fn(x) { return raw(x) }", "return [raw(x) for x in [1]]"):
            with self.subTest(body=body):
                source = RULE + RAW + "skill checked() -> Any { " + body + " }\n" + MAIN
                self.compile(source, HOST, reject=True)

    def test_hidden_helpers_do_not_grant_authority(self):
        source = "reach { direct raw from __fn0 }\n" + RAW
        self.compile(source + "skill main() -> Any { return () => raw(41) }", HOST, reject=True)
        self.compile(RULE + RAW + "skill main() -> Any { return __ref_raw(41, null) }",
                     HOST, reject=True, wrapper=True)
        for literal in ('"raw"', "'raw'"):
            with self.subTest(literal=literal):
                source = "reach { direct raw from rt_checked }\n" + RAW
                source += "skill rt_checked() -> Any { return faddr(" + literal + ") }\n"
                self.compile(source + MAIN, HOST, reject=True)

    def test_bad_declarations(self):
        for directive in ("direct raw", "direct raw by checked", "direct raw from",
                          "direct raw from checked checked", "direct raw from checked, helper",
                          'direct "raw" from checked', "direct raw from 1", "direct absent from checked",
                          "direct main from checked", "direct len from checked", "direct peek from checked",
                          "direct rt_private from checked"):
            with self.subTest(directive=directive):
                source = RAW + MAIN + "skill rt_private() -> Any { return 1 }\n"
                self.compile(source + "reach { " + directive + " }", "softwell", reject=True)
        for extra in (RULE, "reach { direct raw from main }", "reach { direct raw from checked"):
            with self.subTest(extra=extra):
                self.compile(RAW + MAIN + RULE + extra, "softwell", reject=True)

    def test_cached_import_cannot_mask_changed_policy(self):
        shared = self.root / "shared.pi"
        shared.write_text(RAW)
        source = 'import "shared.pi"\nskill main() -> Any { return raw(41) }'
        self.compile(source, HOST, cache=True)
        self.assertEqual(self.compile(source, HOST, cache=True), "pic: cached")
        shared.write_text(RAW + RULE)
        self.compile(source, HOST, cache=True, reject=True)


if __name__ == "__main__":
    unittest.main()
