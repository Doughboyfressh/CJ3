"""Whole-file admission of the two native vocabulary formats."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


LEARN = LISTLEARN = None
if __name__ == "__main__":
    LEARN, LISTLEARN = (Path(arg).resolve() for arg in sys.argv[1:3])
    del sys.argv[1:3]

SCALAR = b"* x p0\nw0 w0 p0\nw1 w1 p0\n+ 1 w0 p0\n+ x p0"
LISTS = b"L L filter == 0 % e 2 p0\nL L map * e e p0\nL L filter < 0 e p0"


@unittest.skipUnless(LEARN and LISTLEARN, "supply native learn and listlearn")
class LegacyWords(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "words.pi"

    def test_extend_prior_words(self):
        # Resume from incomplete CRLF files, including calls to earlier words.
        lists = LISTS.replace(b"\nL L filter <", b"\nL L w1 p0\nL L filter <")
        for binary, words, count, expected in (
            (LEARN, SCALAR, 2, b"2 words"),
            (LISTLEARN, lists, 3, b"3 list words"),
        ):
            with self.subTest(binary=binary):
                self.path.write_bytes(b"\r\n".join(words.splitlines()[:count]) + b"\r\n")
                out = subprocess.check_output([binary, self.path], timeout=180)
                self.assertEqual(out.splitlines()[0], b"Pi starts with " + expected + b" of its own.")
                self.assertEqual(self.path.read_bytes(), words)

    def reject(self, binary, prefix, invalid):
        for record in invalid:
            with self.subTest(binary=binary, record=record):
                data = prefix + b"\n" + record
                self.path.write_bytes(data)
                result = subprocess.run([binary, self.path], capture_output=True, timeout=15)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(b"Invalid experiment vocabulary.", result.stdout + result.stderr)
                self.assertEqual(self.path.read_bytes(), data)
                self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_reject_scalar(self):
        self.reject(LEARN, b"* x p0", [
            b"x trailing", b"x w99", b"w1 p0", b"w0", b"w0 p0 p0", b"w-1 p0",
            b"w00 p0", b"w0x p0", b"+ x", b"foo x y", b"+ x p2", b"1junk",
            b"x\x00", b"\xff", b"neg " * 70 + b"x", LISTS,
        ])

    def test_reject_list(self):
        self.reject(LISTLEARN, b"L L rev p0", [
            b"L I sum p0 trailing", b"L I sum p0 w99", b"L L w1 p0", b"L L w0",
            b"L I w0 p0", b"I L w0 p0", b"L L w00 p0", b"X L x", b"L X p0",
            b"L I", b"L I sum e", b"L L bogus p0", b"L L map e", b"L I sum p1",
            b"L L filter + e e p0", b"F L map + p0 e x", b"L L p0\x00", b"\xff", SCALAR,
        ])


if __name__ == "__main__":
    unittest.main()
