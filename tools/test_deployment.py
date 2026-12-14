"""Exercise the native replay/frontier transaction on isolated synthetic records."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
CHECK = Path(sys.argv.pop(1)).resolve()
BASE = b"attempts 8\ndays 1\nmonotropic 0\n"


def frame(data):
    return frame_body(json.dumps(data, sort_keys=True, separators=(",", ":")))


def frame_body(body):
    digest = hashlib.sha256(body.encode("ascii")).hexdigest()
    return '{"data":' + body + ',"sha256":"' + digest + '"}'


class Deployment(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=ROOT / "out")
        self.addCleanup(temp.cleanup)
        self.cwd = Path(temp.name)
        self.out = self.cwd / "out"
        self.out.mkdir()
        (self.out / "deploy-test-only").write_bytes(b"synthetic")
        self.active = self.out / "pi.genome"
        self.active.write_bytes(BASE)
        self.backup = self.out / "pi.genome.prev"
        self.marker = self.out / "pi_deploy.txt"
        self.ledger = self.out / "pi_locked.txt"

    def worker(self, *args):
        return subprocess.run(
            [CHECK, *map(str, args)], cwd=self.cwd, capture_output=True,
            text=True, timeout=30, check=True,
        ).stdout.strip()

    def score(self, solved, suite="synthetic", days=10, *flags):
        return self.worker("score", solved, suite, days, *flags)

    def read(self, line):
        data = json.loads(line)["data"]
        self.assertEqual(line, frame(data))
        return data

    def receipt(self):
        return self.read(self.marker.read_text(encoding="ascii"))

    def attempts(self):
        return int(dict(row.split() for row in self.active.read_text().splitlines())["attempts"])

    def publish(self):
        self.assertEqual(self.worker("publish", 6), "published")
        self.assertEqual(self.attempts(), 6)
        self.assertEqual(self.receipt()["phase"], "pending")

    def test_dream_preserves_verified_practice(self):
        self.assertEqual(self.worker("retention"), "retained")

    def test_measured_regression_reverts_once(self):
        self.assertIn("recorded", self.score(9))
        self.publish()
        prev = self.backup.read_bytes()
        self.assertIn("REVERTED", self.score(7))
        self.assertEqual(self.active.read_bytes(), prev)
        self.assertEqual(self.attempts(), 8)
        self.assertEqual(self.worker("recover"), "reverted")
        receipt = self.receipt()
        self.assertEqual((receipt["prev"]["attempts"], receipt["winner"]["attempts"]), (8, 6))
        lines = self.ledger.read_text().splitlines()
        rows = [self.read(line) for line in lines]
        self.assertEqual([receipt["prior_digest"], receipt["winner_digest"]],
                         [json.loads(line)["sha256"] for line in lines])
        self.assertEqual([row["profile"] for row in rows], [receipt["prev"], receipt["winner"]])
        self.assertEqual([row["solved"] for row in rows], [9, 7])
        for row in rows:
            self.assertEqual(row["profile"]["days"], 1)
            self.assertEqual(row["evaluated"], dict(row["profile"], days=10, retrieval=1))
            self.assertEqual(row["evaluated"]["monotropic"], 0)
            self.assertEqual(row["suite"], hashlib.sha256(b"synthetic").hexdigest())
        self.assertIn("recorded", self.score(1))
        self.assertEqual(self.receipt(), receipt)

    def test_pending_guard_and_single_use_acceptance(self):
        self.score(9)
        self.publish()
        self.assertIn("awaiting", self.worker("check"))
        self.assertIn("awaiting", self.worker("publish", 5))
        self.assertEqual(self.worker("improve"), "0")
        self.assertEqual(self.attempts(), 6)
        self.assertIn("ACCEPTED", self.score(9))
        self.assertIn("recorded", self.score(3))
        self.assertEqual(self.worker("recover"), "accepted")
        self.assertEqual(self.attempts(), 6)
        self.assertEqual(self.worker("publish", 5), "published")
        self.assertEqual(self.receipt()["id"], 2)
        self.assertIn("ACCEPTED", self.score(4))
        self.assertEqual(self.worker("improve"), "1")
        self.assertEqual(self.attempts(), 4)

    def test_incomparable_results_leave_the_matching_verdict_open(self):
        self.score(9)
        self.publish()
        self.assertIn("Invalid evaluation", self.score(16))
        self.assertIn("Experimental", self.score(2, "synthetic", 10, "override"))
        self.assertEqual(len(self.ledger.read_text().splitlines()), 1)
        self.assertIn("still pending", self.score(2, "different"))
        self.assertIn("still pending", self.score(2, days=1))
        self.assertEqual(self.attempts(), 6)
        self.assertIn("REVERTED", self.score(5))

    def test_no_previous_score_never_claims_acceptance(self):
        self.publish()
        self.assertIn("No comparable", self.score(1))
        self.assertEqual(self.worker("recover"), "unverified")
        self.assertEqual(self.attempts(), 6)

    def test_frontier_score_from_before_profile_isolation_is_incomparable(self):
        self.score(9)
        prior = self.read(self.ledger.read_text().strip())
        prior["solver"] = "crep-v9"
        self.ledger.write_bytes((frame(prior) + "\n").encode())
        self.publish()
        self.assertIn("No comparable", self.score(1))
        self.assertEqual(self.receipt()["phase"], "unverified")
        self.assertEqual(self.attempts(), 6)

    def test_legacy_and_damaged_rows_cannot_authorize_reversion(self):
        self.score(9)
        bad = self.ledger.read_bytes().replace(b'"solved":9', b'"solved":8')
        self.ledger.write_bytes(b'{"g":"{"attempts":8}","locked":15}\n' + bad)
        self.marker.write_bytes(b'{"winner":"{"attempts":6}"}')
        self.assertEqual(self.worker("recover"), "none")
        self.publish()
        self.assertIn("No comparable", self.score(1))
        self.assertEqual(self.attempts(), 6)

    def test_valid_digest_cannot_authorize_a_damaged_receipt(self):
        self.publish()
        winner = self.active.read_bytes()
        backup = self.backup.read_bytes()
        body = json.dumps(self.receipt(), sort_keys=True, separators=(",", ":"))
        for damaged in (body+"junk", '{"id":7,'+body[1:],
                        body.replace('"id":1', '"id":true'),
                        body.replace('"days":1,', '"days":true,', 1)):
            with self.subTest(body=damaged):
                self.assertNotEqual(damaged, body)
                framed = frame_body(damaged).encode("ascii")
                self.marker.write_bytes(framed)
                self.assertIn("Cannot verify", self.worker("recover"))
                self.assertEqual(self.marker.read_bytes(), framed)
                self.assertEqual(self.active.read_bytes(), winner)
                self.assertEqual(self.backup.read_bytes(), backup)

    def test_valid_digests_cannot_make_damaged_scores_comparable(self):
        self.score(9)
        prior = self.read(self.ledger.read_text().strip())
        body = json.dumps(prior, sort_keys=True, separators=(",", ":"))
        rows = [body+"junk", '{"solved":0,'+body[1:], body.replace('"solved":9', '"solved":true')]
        self.assertNotIn(body, rows)
        self.ledger.write_bytes("".join(frame_body(row)+"\n" for row in rows).encode("ascii"))
        self.publish()
        self.assertIn("No comparable", self.score(1))
        self.assertEqual(self.worker("recover"), "unverified")
        self.assertEqual(self.attempts(), 6)

    def test_stale_score_and_superseding_profile_change(self):
        self.score(9)
        before = self.ledger.read_bytes()
        self.assertIn("Stale", self.worker("late", 1, "synthetic", 10))
        self.assertEqual(before, self.ledger.read_bytes())
        self.assertEqual(self.worker("recover"), "pending")
        self.active.write_bytes(b"attempts 4\n")
        self.assertEqual(self.worker("recover"), "superseded")
        self.assertIn("recorded", self.score(1))
        self.assertEqual(self.attempts(), 4)

    def test_writer_conflict_and_stale_publication(self):
        self.assertIn("lock unavailable", self.worker("busy"))
        self.assertEqual(self.active.read_bytes(), BASE)
        self.assertIn("discarded", self.worker("late-publish"))
        self.assertEqual(self.attempts(), 4)
        self.assertFalse(self.marker.exists())
        self.assertFalse(self.backup.exists())

    def test_write_failures_before_commit_keep_active_policy(self):
        self.marker.mkdir()
        self.assertIn("Could not save", self.worker("publish", 6))
        self.assertEqual(self.active.read_bytes(), BASE)
        self.assertFalse(self.backup.exists())
        self.marker.rmdir()
        self.backup.mkdir()
        self.assertIn("Could not verify", self.worker("publish", 6))
        self.assertEqual(self.active.read_bytes(), BASE)
        self.assertEqual(self.worker("recover"), "aborted")
        self.backup.rmdir()
        marker = self.marker.read_bytes()
        self.active.unlink()
        self.active.mkdir()
        self.assertIn("invalid profile genome", self.worker("publish", 6))
        self.assertTrue(self.active.is_dir())
        self.assertIn("invalid profile genome", self.worker("recover"))
        self.assertEqual(self.marker.read_bytes(), marker)
        self.assertFalse(self.backup.exists())
        self.assertEqual(list(self.out.glob("*.next-*")), [])

    def test_invalid_policy_does_not_resolve_a_pending_deployment(self):
        self.publish()
        marker = self.marker.read_bytes()
        backup = self.backup.read_bytes()
        winner = self.active.read_bytes()
        for damaged in (b"days 0\n", b"days\t1\n", b"attempts 2\ndays 1 incomplete\n"):
            self.active.write_bytes(damaged)
            self.assertIn("invalid profile genome", self.score(8))
            self.assertEqual(self.marker.read_bytes(), marker)
            self.assertEqual(self.backup.read_bytes(), backup)
            self.assertEqual(self.active.read_bytes(), damaged)
            self.assertFalse(self.ledger.exists())
        self.active.write_bytes(winner)
        self.assertEqual(self.worker("recover"), "pending")

    def test_ledger_write_failure_preserves_pending(self):
        self.publish()
        self.ledger.mkdir()
        self.assertIn("Could not record", self.score(7))
        self.assertEqual(self.worker("recover"), "pending")
        self.assertEqual(self.attempts(), 6)

    def test_corrupt_marker_or_backup_stops_changes(self):
        self.score(9)
        self.publish()
        marker = self.marker.read_bytes()
        self.marker.write_bytes(marker[:-1])
        self.assertIn("Cannot verify", self.score(1))
        self.assertIn("Cannot verify", self.worker("publish", 4))
        self.marker.write_bytes(marker)
        backup = self.backup.read_bytes()
        self.backup.write_bytes(b"attempts 3\n")
        self.assertIn("Cannot verify", self.score(1))
        self.assertEqual(self.attempts(), 6)
        self.backup.write_bytes(backup)
        self.assertIn("REVERTED", self.score(1))
        self.assertEqual(self.active.read_bytes(), backup)

    def test_stop_before_genome_rename_aborts_provisional_marker(self):
        self.publish()
        self.active.write_bytes(BASE)
        self.backup.unlink()
        self.assertEqual(self.worker("recover"), "aborted")
        self.assertEqual(self.active.read_bytes(), BASE)
        self.publish()

    def test_recovery_on_both_sides_of_the_restore_rename(self):
        self.score(9)
        self.publish()
        winner = self.active.read_bytes()
        self.assertIn("REVERTED", self.score(7))
        restored = self.active.read_bytes()
        intent = frame(dict(self.receipt(), phase="reverting")).encode("ascii")
        for before in (winner, restored):
            self.active.write_bytes(before)
            self.marker.write_bytes(intent)
            self.assertEqual(self.worker("recover"), "reverted")
            self.assertEqual(self.active.read_bytes(), restored)
            self.assertEqual(self.worker("recover"), "reverted")
        self.active.write_bytes(b"attempts 4\n")
        self.marker.write_bytes(intent)
        self.assertEqual(self.worker("recover"), "superseded")
        self.assertEqual(self.attempts(), 4)


if __name__ == "__main__":
    unittest.main()
