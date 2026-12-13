"""Exercise the self-hosted compiler and native chat in disposable checkouts."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
HOST = "windows" if os.name == "nt" else "linux"
COMPILER = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" else None
CHAT = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" else None


@unittest.skipUnless(COMPILER and CHAT, "supply compiler and chat binaries")
class JobCache(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "out"
        self.out.mkdir()
        self.pic = self.out / ("pic.exe" if HOST == "windows" else "pic")
        shutil.copy2(COMPILER, self.pic)
        native = self.root / "examples/native"
        native.mkdir(parents=True)
        self.runtime = native / "rt.pi"
        shutil.copy2(ROOT / "examples/native/rt.pi", self.runtime)
        for name in ("pic.pi", "grown.pi"):
            shutil.copy2(ROOT / "examples" / name, native.parent / name)
        self.src = "examples/native/probe.pi"
        (self.root / self.src).write_text(
            'import "middle.pi"\nskill main() -> Any { return value() ++ arg(1) }\n')
        (native / "middle.pi").write_text('import "leaf.pi"\n')
        self.leaf = native / "leaf.pi"
        self.leaf.write_text('skill value() -> Any { return "old " }\n')

    def invoke(self, *args):
        result = subprocess.run(args, cwd=self.root, text=True, capture_output=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout.strip()

    def build(self, name, target=HOST):
        return self.invoke(self.pic, self.src, "out/" + name, target, "--cache")

    def test_guest_sources_and_library_shims_do_not_enter_the_host_cache(self):
        native = self.root / "examples/native"
        for name in ("pkgtest", "wordlib"):
            shutil.copy2(ROOT / "examples/native" / (name + ".pi"), native)
        # Also test a new name and Windows line endings. Target selection
        # follows the source declaration, independent of file name.
        (native / "alt.pi").write_bytes(b"# target softwell\r\nskill main() -> Any { return 7 }\r\n")
        (native / "bad.pi").write_text("skill main(args) -> Any { return null }\n")
        self.assertEqual(self.invoke(CHAT, "ask", "List programs").splitlines()[-1], "probe")
        self.assertEqual(self.invoke(CHAT, "ask", "List guests").splitlines()[-1], "alt, pkgtest")
        for name in ("alt", "pkgtest"):
            self.assertIn("Softwell guest", self.invoke(CHAT, "ask", "Run program " + name))
        for name in ("bad", "wordlib"):
            self.assertIn("Unknown native program", self.invoke(CHAT, "ask", "Run program " + name))
        self.assertFalse((self.out / "pi_compiles.txt").exists())

    def test_chat_reuses_code_only_and_never_runs_a_stale_program(self):
        def ask(arg):
            return self.invoke(CHAT, "ask", "Run program probe | " + arg)

        self.assertEqual(ask("first"), "old first")
        self.assertEqual(ask("new arguments"), "old new arguments")
        log = self.out / "pi_compiles.txt"
        self.assertEqual(log.read_text().count("=== ok"), 1)
        # Nested import changed with the same size and modification time.
        stamp = self.leaf.stat().st_mtime_ns
        self.leaf.write_bytes(self.leaf.read_bytes().replace(b"old", b"new"))
        os.utime(self.leaf, ns=(stamp, stamp))
        self.assertEqual(ask("again"), "new again")
        self.leaf.unlink()
        self.assertIn("Compilation failed.", ask("missing"))
        self.leaf.write_text("skill value() -> Any { return unknown_skill() }\n")
        self.assertIn("Compilation failed.", ask("broken"))
        self.assertEqual(log.read_text().count("=== compile failed"), 2)
        self.assertFalse(list(self.out.glob("chat-worker-*")))

    def test_inputs_corruption_and_cross_compilation(self):
        self.assertTrue(self.build("first").isdigit())
        expected = (self.out / "first").read_bytes()
        self.assertEqual(self.build("second"), "pic: cached")
        self.assertEqual((self.out / "second").read_bytes(), expected)
        entry, = self.out.glob("pic-job-*")
        broken = bytearray(entry.read_bytes())
        broken[-1] ^= 1
        entry.write_bytes(broken)
        self.assertTrue(self.build("repair").isdigit())
        self.assertEqual((self.out / "repair").read_bytes(), expected)
        for path in (self.root / self.src, self.runtime, self.root / "examples/grown.pi",
                     self.root / "examples/pic.pi", self.pic):
            with self.subTest(changed=path.name):
                with path.open("ab") as stream:
                    stream.write(b"\n# new revision\n")
                self.assertTrue(self.build("changed").isdigit())
                self.assertEqual(self.build("warm"), "pic: cached")
        other = "linux" if HOST == "windows" else "windows"
        self.assertTrue(self.build("other", other).isdigit())
        self.assertEqual(self.build("other-copy", other), "pic: cached")
        self.assertEqual((self.out / "other-copy").read_bytes()[:2],
                         b"MZ" if other == "windows" else b"\x7fE")
        self.assertEqual(self.build("host-again"), "pic: cached")

    def test_concurrent_publication_and_uncached_output(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(self.build, ["one", "two"]))
        self.assertEqual(self.build("warm"), "pic: cached")
        self.assertTrue(self.invoke(self.pic, self.src, "out/plain", HOST).isdigit())
        for name in ("one", "two", "warm"):
            self.assertEqual((self.out / name).read_bytes(), (self.out / "plain").read_bytes())
        self.assertFalse(list(self.out.glob("pic-job-*.tmp-*")))

    def test_runtime_digest_matches_standard_sha256(self):
        (self.root / self.src).write_text(
            'skill main() -> Any { return rt_sw_sha256_hex(read_file("data")) }\n')
        exe = self.out / ("digest.exe" if HOST == "windows" else "digest")
        self.invoke(self.pic, self.src, exe)
        for size in (0, 55, 56, 63, 64, 65, 65539):
            data = (bytes(range(256)) * 257)[:size]
            (self.root / "data").write_bytes(data)
            self.assertEqual(self.invoke(exe), hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    unittest.main(verbosity=2)
