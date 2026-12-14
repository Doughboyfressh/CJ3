"""Native improvement jobs continue deterministic trials across chat sessions."""
from pathlib import Path
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

from profile_checkpoint import ProfileStore

ROOT = Path(__file__).resolve().parents[1]
IMPROVE, CHAT, PIC = [Path(sys.argv.pop(1)).resolve() for _ in range(3)]
SHORT = "days 1\nattempts 1\ncap 40\nmaxsize 4\nshards 1\ndreams 0\nnightwords 3\nfallback 0\n"
WINNER = SHORT.replace("attempts 1", "attempts 4").replace("nightwords 3", "nightwords 0")


def link_or_copy(source, target):
    try:
        target.symlink_to(source, target_is_directory=source.is_dir())
    except OSError:
        if source.is_dir():
            shutil.copytree(source, target)
        else:
            shutil.copy2(source, target)


class Improve(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT / "out")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.profile = self.root / ".pi-profile"
        self.profile.mkdir()
        (self.profile / "active").write_text("1\n")
        (self.root / "out").mkdir()
        self.genome = self.profile / "pi.genome"
        self.genome.write_bytes(SHORT.encode())
        self.history = self.profile / "pi.genome.improve"

    def worker(self, path, rounds=1, check=True):
        return subprocess.run([IMPROVE, path, str(rounds)], cwd=self.root,
                              text=True, capture_output=True, timeout=45, check=check)

    def teach(self):
        points = [(2, 3), (3, 4), (4, 2), (5, 3), (6, 4), (7, 2)]
        turns = [f"Example: pack {a} crates with {b} extras => {(a+b)*b}" for a, b in points]
        turns.append("pack 11 crates with 7 extras")
        replies = subprocess.check_output([CHAT], cwd=self.root, input="\n".join(turns) + "\n",
                                          text=True, timeout=45)
        self.assertIn("126\n", replies)
        saved = (self.profile / "cognition.txt").read_bytes().strip().splitlines()[-1]
        pattern = "pack @a crates with @b extras"
        tree = json.loads(saved[:-4])["library"][pattern]["mind"]
        return ["chat:" + pattern, tree, "lists", 1, 1, 0, 0]

    def build_helper(self, name):
        helper = self.root / "out" / (name + (".exe" if os.name == "nt" else ""))
        build = subprocess.run([PIC, f"examples/native/{name}.pi", helper], cwd=ROOT,
                               text=True, capture_output=True, timeout=120)
        self.assertTrue(build.returncode == 0 and helper.is_file(), build.stdout + build.stderr)
        return helper

    def test_certificate_round_trip_matches_the_live_scorer(self):
        helper = self.build_helper("crepcheck")
        report = subprocess.check_output([helper, "quick"], cwd=self.root, text=True, timeout=45)
        self.assertIn("CREP CHECK PASS", report)
        self.assertNotIn("FAIL", report)
        self.assertFalse((self.root / "out" / "crep.txt").exists())

    def test_per_task_validation_final_and_verified_practice_gates(self):
        helper = self.build_helper("improvecheck")
        n = ["v", "n"]
        records = [self.teach(), ["x^2", ["op", "*", [n, n]], "numbers", 1, 1, 0, 0],
                   ["taught: parcel count", n, "numbers", 1, 1, 0, 0]]
        memory = self.root / "out" / "practice.txt"
        memory.write_bytes(("\n".join(map(json.dumps, records)) + "\n").encode())
        trace = ROOT / "examples/native/golden/replay-trace.txt"
        run = subprocess.run([helper, memory, trace], cwd=self.root,
                             text=True, capture_output=True, timeout=45)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn("improvecheck PASS", run.stdout)
        self.assertNotIn("LOCKED TEST", run.stdout)
        self.assertFalse(self.history.exists())
        self.assertEqual(self.genome.read_bytes(), SHORT.encode())

    def test_replay_rejects_incomplete_or_mismatched_records(self):
        helper = self.build_helper("improvecheck")
        rows = (ROOT / "examples/native/golden/replay-trace.txt").read_text().splitlines()
        target = self.root / "out" / "invalid.trace"

        def replace(i, **fields):
            changed = rows.copy()
            changed[i] = json.dumps({**json.loads(rows[i]), **fields})
            return changed

        night = next(i for i, row in enumerate(rows) if json.loads(row)["k"] == "night")
        queue = json.loads(rows[night - 1])["queue"]
        consts = json.loads(rows[night])["consts"]
        altered = json.loads(rows[night])["sols"]
        self.assertEqual(altered[0][0], "x^2")
        altered[0][1] = ["v", "n"]
        cases = {
            "unverified program counted as a practice success": replace(night, sols=altered),
            "missing answer record": rows[:1] + rows[2:],
            "duplicate attempt": rows[:2] + rows[1:],
            "duplicate checkpoint": rows[:night] + rows[night - 1:],
            "duplicate final": rows + rows[-1:],
            "truncated final": rows[:-1] + [rows[-1][:-1]],
            "truncated string": rows + ['{"k":"attempt'],
            "duplicate field": rows[:-1] + ['{"work":0,' + rows[-1][1:]],
            "trailing junk": rows[:-1] + [rows[-1] + "x"],
            "reordered attempts": rows[:1] + [rows[2], rows[1]] + rows[3:],
            "boolean day": replace(1, day=True),
            "boolean prediction": replace(1, p=False),
            "boolean library index": replace(1, lib_night=False),
            "boolean prefix": replace(1, solved_prefix=False),
            "wrong domain": replace(1, domain="lists"),
            "wrong library": replace(1, lib_night=1),
            "missing prediction": replace(1, p=None),
            "inconsistent prediction": replace(1, p=900),
            "phantom retry": replace(night - 1, queue=queue + queue[:1]),
            "invalid constant": replace(night, consts={**consts, "numbers": ["x"]}),
            "missing effort": replace(1, effort=None),
            "changed work": replace(1, effort=0),
            "changed outcome": replace(1, got=0, prog=""),
            "missing schedule": replace(0, genome=[]),
            "invalid initial vocabulary": replace(0, lib0=["I I * n"]),
            "malformed episode": replace(night, sols=[["x^2"]]),
            "missing active mask": replace(night, active={}),
            "missing final checkpoint": replace(-1, lib=[]),
        }
        for reason, lines in cases.items():
            with self.subTest(reason=reason):
                target.write_bytes(("\n".join(lines) + "\n").encode())
                run = subprocess.run([helper, "invalid-trace", target], cwd=self.root,
                                     text=True, capture_output=True, timeout=10)
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                self.assertIn("rejected trace", run.stdout)

    def test_frontier_dream_uses_trial_days_and_preserves_profile_schedule(self):
        frontier = self.build_helper("frontier")
        # The worker uses out/frontier as its report directory.
        frontier = frontier.rename(self.root / frontier.name)
        replay = self.build_helper("replay")
        report = self.root / "out" / "frontier" / "single"
        report.mkdir(parents=True)
        # Keep the profile's default 18 days. Run a shorter trial with HDPI
        # enabled only for the experiment and no external evaluation suite.
        settings = b"attempts 2\nmaxsize 4\ncap 40\ndreams 0\nnightwords 0\nshards 1\n"
        self.genome.write_bytes(settings)

        def run(*args):
            return subprocess.check_output(args, cwd=self.root, text=True, timeout=45)

        self.assertIn("no locked verdict", run(frontier, "single", "absent.txt", "2", "1"))
        trace = self.profile / "pi_trace_2.trace"
        diary = report / "life2.txt"
        rows = [json.loads(line) for line in trace.read_text().splitlines()]
        self.assertEqual(rows[0]["days"], 2)
        diagnostics = [line for line in diary.read_text().splitlines() if "night: HDPI" in line]
        self.assertTrue(diagnostics)
        self.assertEqual([line for row in rows if row["k"] == "night" for line in row["hdpi"]],
                         diagnostics)
        trial = self.root / "trial.genome"
        trial.write_bytes(settings + b"days 2\nhdpi 1\n")
        # A concurrent caller's scratch files must remain invisible and
        # unchanged, even when continuing a life with nonempty episodes.
        sentinels = [self.root / "out" / name for name in ("replay-lib.txt", "replay-epi.txt")]
        self.assertTrue(rows[0]["epi0"])
        for path in sentinels:
            path.write_bytes(b"other trial")
        self.assertIn("REPLAY PROOF: PASS", run(replay, trace, trial, "check", diary))
        self.assertTrue(all(path.read_bytes() == b"other trial" for path in sentinels))
        self.assertIn("different trial length", run(replay, trace, self.genome, "check", diary))

        # Do not let native true stand in for one recorded day.
        run(frontier, "single", "absent.txt", "1")
        short = self.profile / "pi_trace_3.trace"
        lines = short.read_text().splitlines()
        meta = json.loads(lines[0])
        self.assertEqual(meta["days"], 1)
        lines[0] = json.dumps({**meta, "days": True})
        short.write_bytes(("\n".join(lines) + "\n").encode())
        self.assertIn("cannot read trace", run(replay, short))
        # Leave the two-day continuation as the most recent valid trial.
        (self.profile / "pi_trace_4.trace").unlink()

        daemon = self.build_helper("swmind4")
        golden = Path("examples/native/golden")
        (self.root / golden).mkdir(parents=True)
        for guest in ("swmind-dreamd.sw", "swmind-dbidx.sw"):
            shutil.copyfile(ROOT / golden / guest, self.root / golden / guest)
        # A named candidate must be checked independently. Ignoring the
        # malformed realw setting would make it look exactly like the active
        # profile, allowing a dream to start and a cache to bank wrong keys.
        named = self.root / "named.genome"
        for malformed in (None, settings + b"realw\t3\n"):
            if malformed is not None:
                named.write_bytes(malformed)
            for args in ((trace, named), (trace, named, "check", diary),
                         (trace, named, "dream"), ("pool", named, "dream")):
                self.assertIn("invalid profile genome", run(replay, *args), args)
            for command in ("cachetest", "dream"):
                failed = subprocess.run([daemon, command, trace, named], cwd=self.root,
                                        capture_output=True, text=True, timeout=10)
                self.assertIn("invalid profile genome", failed.stdout + failed.stderr)
            self.assertEqual(self.genome.read_bytes(), settings)
            self.assertFalse((self.profile / "pi_deploy.txt").exists())
        # The fixture has different search settings, so the first walk
        # must perform fresh searches and the sibling can reuse them.
        named.write_bytes(settings + b"days 2\n")
        cache = run(daemon, "cachetest", ROOT / golden / "replay-trace.txt", named)
        self.assertIn("cand7 nomerge hits 0 misses 4", cache)
        self.assertIn("cand7 merged hits 4 misses 0", cache)
        # Even when the recorded policy allows scheduling probes, their
        # practice estimate includes the nights' retrieval searches.
        self.assertGreater(sum(row["effort"] for row in rows if row["k"] == "retrieval"), 0)
        run(daemon, "dream", trace, trial)
        schedule = (self.root / "out" / "m4-dream.log").read_text()
        self.assertIn(f"work_est {rows[-1]['work']}\n", schedule)
        for malformed in (b"days 0\n", b"days 3 incomplete\n", b"days\t0\n", b"days\t3\n"):
            self.genome.write_bytes(settings + malformed)
            self.assertIn("invalid profile genome", run(replay, "pool", self.genome, "dream"))
            failed = subprocess.run([daemon, "dream", trace, self.genome], cwd=self.root,
                                    capture_output=True, text=True, timeout=10)
            self.assertIn("invalid profile genome", failed.stdout + failed.stderr)
            self.assertEqual(self.genome.read_bytes(), settings + malformed)
            self.assertFalse((self.profile / "pi_deploy.txt").exists())
        self.genome.write_bytes(settings)
        scheduled = run(daemon, "dream", trace, self.genome)
        self.assertEqual(self.genome.read_bytes(), settings)
        dream = run(replay, "pool", self.genome, "dream")
        summary = re.search(r"(\d+) candidates, \1 evaluated, 0 skipped .*cost (\d+) tries", dream)
        self.assertIsNotNone(summary, dream)
        count, cost = map(int, summary.groups())
        self.assertIn(f"evaluated {count} spent {cost} remaining", scheduled)
        log = (self.root / "out" / "m4-dream.log").read_text()
        ids = re.findall(r"daemon: spawn .*? id (\d+) ", log)
        self.assertEqual(sorted(map(int, ids)), list(range(2, count + 1)))
        self.assertIn("deployed: pi.genome", dream)
        self.assertTrue(all(path.read_bytes() == b"other trial" for path in sentinels))
        self.assertIn("winner " + dream.split("replay: winner ")[1].split(" (validation")[0],
                      scheduled)
        receipt = json.loads((self.profile / "pi_deploy.txt").read_text())["data"]
        for policy in (receipt["prev"], receipt["winner"]):
            self.assertEqual((policy["days"], policy["hdpi"]), (18, 0))
        self.assertIn("days 18", self.genome.read_text().splitlines())

    def test_chat_discoveries_cannot_change_validation_or_final_comparison(self):
        def trial():
            path = self.root / "out" / "trial.genome"
            history = path.with_suffix(".genome.improve")
            history.unlink(missing_ok=True)
            path.write_bytes(WINNER.encode())
            report = self.worker(path, 2).stdout
            self.assertIn("LOCKED TEST", report)
            return report, path.read_bytes(), history.read_bytes()

        baseline = trial()
        self.teach()
        journal = self.profile / "cognition.txt"
        saved = journal.read_bytes()
        self.assertEqual(trial(), baseline)
        self.assertEqual(journal.read_bytes(), saved)

    def test_chat_advances_and_checkpoint_replays_next_proposal(self):
        for name in ("examples", "src", "tools"):
            link_or_copy(ROOT / name, self.root / name)
        link_or_copy(PIC, self.root / "out" / ("pic.exe" if os.name == "nt" else "pic"))
        store = ProfileStore(self.root)

        def chat_round():
            with store.session():
                chat = subprocess.run([CHAT], cwd=self.root, input="improve yourself\n",
                                      text=True, capture_output=True, timeout=120)
                self.assertEqual(chat.returncode, 0, chat.stdout + chat.stderr)
                self.assertIn("done", chat.stdout)
            report = (self.profile / "pi_report.txt").read_text()
            self.assertIn("Validation kept 0 changes. Genome unchanged.", report)
            self.assertNotIn("deployed:", report)
            self.assertNotIn("LOCKED TEST", report)
            self.assertEqual(self.genome.read_bytes(), SHORT.encode())
            return re.findall(r"validation: round 1: (.+?) -> \d+ of ", report)[-1]

        self.assertEqual(chat_round(), "nightwords 3 -> 2")
        first = self.history.read_bytes()
        anchor = store.commit(anchor=True)
        self.assertEqual(chat_round(), "nightwords 3 -> 4")
        second = self.history.read_bytes()
        self.assertNotEqual(first, second)
        store.restore(anchor)
        self.assertEqual(self.history.read_bytes(), first)
        self.assertEqual(chat_round(), "nightwords 3 -> 4")
        self.assertEqual(self.history.read_bytes(), second)

    def test_previous_baseline_is_skipped_after_a_genome_change(self):
        self.worker(self.genome)
        # Cursor 1 now points at 2 -> 3, the starting policy already measured.
        self.genome.write_text(SHORT.replace("nightwords 3", "nightwords 2"))
        result = self.worker(self.genome)
        self.assertIn("round 1: dreams 0 -> 2", result.stdout)
        self.assertNotIn("round 1: nightwords 2 -> 3", result.stdout)

    def test_more_practice_solves_cannot_replace_earlier_successes(self):
        # Interleaving domains solves five practice tasks instead of three,
        # but loses two of the number tasks. The aggregate rule would win.
        original = WINNER.replace("attempts 4", "attempts 5").encode()
        self.genome.write_bytes(original)
        result = self.worker(self.genome, 8)
        baseline = re.search(r"validation: (\d+ of \d+).*practice learned 3\n", result.stdout)
        self.assertIsNotNone(baseline, result.stdout)
        self.assertRegex(result.stdout, rf"monotropic 1 -> 0 -> {baseline[1]}.*practice learned 5 +rejected \(lost")
        self.assertNotIn("LOCKED TEST", result.stdout)
        self.assertNotIn("deployed:", result.stdout)
        self.assertEqual(self.genome.read_bytes(), original)

    def test_custom_genome_cannot_claim_an_evidence_file_or_writer_lock(self):
        for target in (self.profile / "demonstrations.txt", self.root / "out/cognition.txt",
                       self.root / "out/pi_deploy.lock"):
            with self.subTest(target=target):
                target.write_bytes(SHORT.encode())
                self.assertIn("Invalid experiment genome path", self.worker(target).stdout)
                self.assertEqual(target.read_bytes(), SHORT.encode())
                self.assertFalse(Path(str(target) + ".improve").exists())

    def test_explicit_genome_deploys_only_the_winning_change(self):
        custom = self.root / "out" / "custom.genome"
        custom.write_text(WINNER)
        result = self.worker(custom, 2)
        self.assertIn("round 1: dreams 0 -> 2", result.stdout)
        self.assertIn("round 2: attempts 4 -> 6", result.stdout)
        self.assertEqual(result.stdout.count("LOCKED TEST"), 1)
        self.assertIn("deployed:", result.stdout)
        values = dict(line.split() for line in custom.read_text().splitlines())
        self.assertEqual((values["attempts"], values["dreams"]), ("6", "0"))
        self.assertTrue(custom.with_suffix(".genome.improve").is_file())
        self.assertFalse(self.history.exists())
        self.assertEqual(self.genome.read_bytes(), SHORT.encode())
        self.assertFalse(list(custom.parent.glob("*.next-*")))

    def test_invalid_explicit_policy_never_enters_improvement_history(self):
        custom = self.root / "out" / "custom.genome"
        original = (SHORT + "realw\t3\n").encode()
        custom.write_bytes(original)
        report = self.worker(custom).stdout
        self.assertIn("Invalid trial genome", report)
        self.assertNotIn("validation:", report)
        self.assertEqual(custom.read_bytes(), original)
        self.assertFalse(custom.with_suffix(".genome.improve").exists())

    def test_torn_history_never_overwrites_a_champion(self):
        self.genome.write_text(WINNER)
        self.history.write_bytes(b"pi-state-1\ncorrupt\n[0]")
        result = self.worker(self.genome, 2, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("state digest mismatch", result.stdout + result.stderr)
        self.assertEqual(self.genome.read_text(), WINNER)
        self.assertEqual(self.history.read_bytes(), b"pi-state-1\ncorrupt\n[0]")

    def test_profile_aliases_respect_unreadable_deployment_evidence(self):
        marker = self.profile / "pi_deploy.txt"
        marker.write_bytes(b"broken")
        for path in (self.genome, "./.pi-profile/pi.genome"):
            result = self.worker(path)
            self.assertIn("Cannot verify the deployment record", result.stdout)
            self.assertNotIn("validation:", result.stdout)
            self.assertFalse(self.history.exists())
        custom = self.root / "out" / "pi.genome"
        custom.write_bytes(SHORT.encode())
        self.assertIn("validation: round 1:", self.worker(custom).stdout)
        self.assertTrue(custom.with_suffix(".genome.improve").is_file())
        self.assertEqual(self.genome.read_bytes(), SHORT.encode())
        self.assertEqual(marker.read_bytes(), b"broken")

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux file name limit")
    def test_failed_history_write_blocks_deployment(self):
        # The requested file fits NAME_MAX but staging its history exceeds it.
        target = self.root / "out" / ("x" * 245)
        target.write_bytes(WINNER.encode())
        result = self.worker(target, 2)
        self.assertIn("Could not save improvement history", result.stdout)
        self.assertNotIn("deployed:", result.stdout)
        self.assertEqual(target.read_bytes(), WINNER.encode())


if __name__ == "__main__":
    unittest.main()
