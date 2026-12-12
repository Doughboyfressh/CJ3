"""Exercise the real reseed installer without touching the checked-in compilers."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
WINDOWS = os.name == "nt"
BUILD = "build.cmd" if WINDOWS else "build.sh"


class Reseed(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        shutil.copy2(ROOT / BUILD, self.root / BUILD)
        # Only stub the expensive suite. Its candidates and status are inputs to the installer.
        suite = self.root / ("test.cmd" if WINDOWS else "test.sh")
        suite.write_text("exit /b %SUITE_STATUS%\n" if WINDOWS else '#!/bin/sh\nexit "$SUITE_STATUS"\n')
        suite.chmod(0o755)
        self.seed = self.root / "seed"
        self.seed.mkdir()
        (self.root / "out").mkdir()
        self.native = self.seed / ("pic.exe" if WINDOWS else "pic")
        self.cross = self.seed / ("pic" if WINDOWS else "pic.exe")
        self.native.write_bytes(b"old native")
        self.native.chmod(0o755)
        self.cross.write_bytes(b"old cross")
        (self.root / "out" / ("t_g2.exe" if WINDOWS else "t_g2")).write_bytes(b"new\x00native")
        self.candidate = self.root / "out" / ("t_gl" if WINDOWS else "t_gw.exe")
        self.candidate.write_bytes(b"new\x1across")

    def reseed(self, success, status=0):
        cmd = ["cmd.exe", "/d", "/c", BUILD] if WINDOWS else ["./" + BUILD]
        env = dict(os.environ, SUITE_STATUS=str(status), PATH=str(self.root) + os.pathsep + os.environ["PATH"])
        result = subprocess.run([*cmd, "reseed"], cwd=self.root, env=env, capture_output=True, timeout=15)
        self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)
        self.assertEqual(self.native.read_bytes(), b"new\x00native" if success else b"old native")
        self.assertEqual(self.cross.read_bytes(), b"new\x1across" if success else b"old cross")
        self.assertEqual(set(self.seed.iterdir()), {self.native, self.cross})
        if not WINDOWS:
            self.assertTrue(os.access(self.native, os.X_OK))

    def test_installs_both_verified_binaries(self):
        self.reseed(True)

    def test_failed_suite_preserves_both_seeds(self):
        self.reseed(False, status=1)

    def test_missing_cross_compiler_preserves_both_seeds(self):
        self.candidate.unlink()
        self.reseed(False)

    def test_second_replace_failure_restores_first_seed(self):
        if WINDOWS:
            # A file open without delete sharing blocks replacement on Windows.
            with self.cross.open("rb"):
                self.reseed(False)
        else:
            move = self.root / "mv"
            move.write_text('#!/bin/sh\n[ "$3" = seed/pic.exe ] && exit 1\nexec /bin/mv "$@"\n')
            move.chmod(0o755)
            self.reseed(False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
