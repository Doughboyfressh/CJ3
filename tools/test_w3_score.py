"""Score only the specified W3 run, its saved instrument and ordered answers."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCORER = Path(__file__).with_name("w3_score.py").resolve()
TABLE = "turns | sparks\n1 3\n4 12\n"


class GeneratedWorld(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        locked = self.home / "workspace/pi-step1-locked"
        locked.mkdir(parents=True)
        (locked / "trial.law").write_text(json.dumps({
            "seed": 1, "degree": 1, "breakpoint": None,
            "in_unit": "turns", "out_unit": "sparks",
            "available": {"1": 3, "4": 12}, "reserved": {"7": 21, "11": 33},
        }))
        self.root = self.home / "trial"
        (self.root / "out").mkdir(parents=True)

    def score(self, *answers, passed=True):
        transcript = self.root / "chat.txt"
        transcript.write_text("".join(f"Estimated {answer} from the assumptions.\n" for answer in answers))
        result = subprocess.run([sys.executable, SCORER, "--name", "trial",
                                 "--chat-out", transcript, "--profile", self.root],
                                env=dict(os.environ, HOME=str(self.home), USERPROFILE=str(self.home)),
                                cwd=self.home, text=True, capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 0 if passed else 1, result.stdout + result.stderr)
        self.assertIn("VERDICT: PASS" if passed else "VERDICT: FAIL", result.stdout)
        return result.stdout

    def test_cache_belongs_to_the_supplied_run_and_table(self):
        cache = "measurement_trial.measure.txt"
        ambient = self.home / ".pi-profile"
        ambient.mkdir()
        (ambient / "active").write_bytes(b"1\n")
        (ambient / cache).write_text("4 1\n" + TABLE)
        (self.root / "out" / cache).write_text("1\n" + TABLE)
        answers = ("21 sparks", "33 sparks")
        self.assertIn("cache: 1 ['1']", self.score(*answers))
        profile = self.root / ".pi-profile"
        profile.mkdir()
        (profile / "active").write_bytes(b"1\n")
        self.assertIn("cache: 0 []", self.score(*answers))
        (profile / cache).write_text("4 4 7\n" + TABLE)
        self.assertIn("cache: 1 ['4']", self.score(*answers))
        (profile / cache).write_text("4\n" + TABLE.replace("4 12", "4 13"))
        self.assertIn("cache: 0 []", self.score(*answers))

    def test_estimates_keep_their_slot_and_unit(self):
        self.score("21", "33 sparks")
        self.score("21 sparks", "33 watts", passed=False)
        self.score("21 sparks", "33 sparks", "11 sparks", passed=False)


if __name__ == "__main__":
    unittest.main()
