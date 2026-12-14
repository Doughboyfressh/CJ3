"""Exercise native writes and compiler output failures in a disposable directory."""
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


def limit_file_size():
    # In the Linux child only, force real short writes followed by EFBIG.
    import resource
    import signal
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (2, 2))


@unittest.skipUnless(COMPILER, "supply a native compiler")
class WriteReceipts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "out"
        self.out.mkdir()
        native = self.root / "examples/native"
        native.mkdir(parents=True)
        shutil.copy2(ROOT / "examples/native/rt.pi", native)
        (self.root / "basic.pi").write_text("skill main() -> Any { return 42 }\n")

    def invoke(self, *args, limited=False, failure=False):
        run = subprocess.run(args, cwd=self.root, text=True, capture_output=True, timeout=90,
                             preexec_fn=limit_file_size if limited else None)
        if failure:
            self.assertNotEqual(run.returncode, 0, run.stdout)
            self.assertIn("pic: cannot write " + args[2], run.stdout + run.stderr)
            self.assertNotIn("pic: cached", run.stdout)
        else:
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        return run.stdout.strip()

    def build_probe(self):
        (self.root / "probe.pi").write_text("""
skill main() -> Any {
  let data = if arg(3) == "empty" { "" } else { [65, 0, 255] }
  let suffix = if arg(3) == "empty" { "" } else { "xyz" }
  return [write_file(arg(1), data), rt_append_file(arg(2), suffix)]
}
""")
        exe = self.out / ("probe.exe" if HOST == "windows" else "probe")
        self.invoke(COMPILER, "probe.pi", str(exe), HOST)
        return exe

    def test_native_receipts_and_bytes(self):
        exe = self.build_probe()
        paths = ("out/replace", "out/log")
        target, log = (self.root / p for p in paths)
        target.write_bytes(b"old contents")
        self.assertEqual(self.invoke(exe, *paths), "[1, 1]")
        self.assertEqual(target.read_bytes(), b"A\x00\xff")
        self.assertEqual(log.read_bytes(), b"xyz")
        self.assertEqual(self.invoke(exe, *paths, "empty"), "[1, 1]")
        self.assertEqual(target.read_bytes(), b"")
        self.assertEqual(log.read_bytes(), b"xyz")
        self.assertEqual(self.invoke(exe, "missing/file", "missing/log"), "[null, 0]")

    @unittest.skipUnless(sys.platform == "linux", "requires Linux file size limits")
    def test_partial_write_and_append_report_failure(self):
        exe = self.build_probe()
        (self.out / "log").write_bytes(b"Q")
        result = self.invoke(exe, "out/replace", "out/log", limited=True)
        self.assertEqual((self.out / "replace").read_bytes(), b"A\x00")
        self.assertEqual((self.out / "log").read_bytes(), b"Qx")
        self.assertEqual(result, "[null, 0]")

    def test_compiler_reports_only_complete_images(self):
        for target in ("linux", "windows", "softwell"):
            with self.subTest(target=target):
                size = self.invoke(COMPILER, "basic.pi", "out/image", target)
                self.assertEqual(int(size), (self.out / "image").stat().st_size)
                self.assertGreater(int(size), 2)
                self.invoke(COMPILER, "basic.pi", "missing/image", target, failure=True)
                if sys.platform == "linux":
                    self.invoke(COMPILER, "basic.pi", "out/image", target, limited=True, failure=True)
                    self.assertEqual((self.out / "image").stat().st_size, 2)

    def test_cache_hit_also_requires_output(self):
        flags = (HOST, "--cache")
        self.invoke(COMPILER, "basic.pi", "missing/image", *flags, failure=True)
        self.assertEqual(list(self.out.iterdir()), [])
        self.invoke(COMPILER, "basic.pi", "out/image", *flags)
        hit = self.invoke(COMPILER, "basic.pi", "out/copy", *flags)
        self.assertEqual(hit, "pic: cached")
        self.assertEqual((self.out / "image").read_bytes(), (self.out / "copy").read_bytes())
        self.invoke(COMPILER, "basic.pi", "missing/image", *flags, failure=True)
        if sys.platform == "linux":
            self.invoke(COMPILER, "basic.pi", "out/copy", *flags, limited=True, failure=True)
            self.assertEqual((self.out / "copy").stat().st_size, 2)


if __name__ == "__main__":
    unittest.main()
