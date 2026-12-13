"""Run python3 tools/test_body_replay.py CHAT against the native chat."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import body_replay


class BodyReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trace = body_replay.capture(CHAT)

    def test_native_episode_and_isolation(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            profile = root / ".pi-profile"
            profile.mkdir()
            marker = profile / "active"
            marker.write_bytes(b"1\n")
            output = root / "body.html"
            subprocess.run([sys.executable, body_replay.__file__, CHAT, output], cwd=root,
                           check=True, timeout=75)
            self.assertEqual(list(profile.iterdir()), [marker])
            self.assertEqual(marker.read_bytes(), b"1\n")
            html = output.read_text(encoding="utf-8")
        payload = html.split('<script id="trace" type="application/json">', 1)[1].split("</script>", 1)[0]
        self.assertEqual(json.loads(payload), self.trace)
        frames = self.trace["frames"]
        self.assertIsNone(frames[0]["sense"]["target"])
        self.assertTrue(any(frame["sense"]["contact"] for frame in frames))
        self.assertTrue(any(frame["steps"] > 0 for frame in frames))
        self.assertEqual(frames[-1]["sense"]["event"], "lifted")

    def test_malformed_or_missing_frames_are_rejected(self):
        frame = self.trace["frames"][0]
        for invalid in ([], [None], [dict(frame, steps=-1)],
                        [dict(frame, sense=dict(frame["sense"], x=10000))],
                        [dict(frame, sense=dict(frame["sense"], effort=True))]):
            with self.assertRaises(ValueError):
                body_replay.render(dict(self.trace, frames=invalid))

    def test_summary_cannot_end_the_trace_element(self):
        text = "</script><script>throw 1</script>"
        html = body_replay.render(dict(self.trace, summary=text))
        self.assertNotIn(text, html)
        self.assertEqual(html.count("</script>"), 2)


if __name__ == "__main__":
    CHAT = Path(sys.argv.pop(1)).resolve()
    unittest.main()
