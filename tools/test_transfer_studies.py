"""Replay the portable transfer studies with one native Mind driver and no donor."""
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
MODULAR = ROOT / "research/eating/pi-mind-reuse"
ROUND7 = MODULAR.parent / "pi-eat-weights-novel-6"
STUDY = runpy.run_path(str(MODULAR / "run.py"))
PIC = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None


def read(folder, name):
    return json.loads((folder / name).read_bytes())


def outcomes(folder):
    """Compare the paired decisions independently of search effort and program spelling."""
    return {
        "primary": [(r["task"], r["arm"], r["audit_correct"], r["audit_size"])
                    for r in read(folder, "results.json")],
        "depth": [(r["arm"], r["full_correct"]) for r in read(folder, "depth-check.json")],
        "curriculum": {flag: [(task, formula is not None) for task, formula, _ in rows]
                       for flag, rows in read(folder, "curriculum.json").items()},
    }


class TransferProtocol(unittest.TestCase):
    def test_only_practice_and_validation_answers_enter_search(self):
        domain = [(i,) for i in range(31)]
        labelled = []

        def answer(x):
            labelled.append(x)
            return sum(x)

        split = STUDY["split_lesson"]
        lesson, shown = split(domain, 0, answer)
        self.assertEqual([len(part) for part in lesson], [16, 12])
        self.assertEqual(len(shown), 28)
        self.assertCountEqual(labelled, shown)
        self.assertEqual(split(domain, 0, sum), (lesson, shown))
        for bad in (domain[:28], domain + [domain[0]]):
            with self.assertRaises(ValueError):
                split(bad, 0, sum)

        audit = STUDY["audited_count"]
        predictions = [None if x in shown else sum(x) for x in domain]
        self.assertEqual(audit(domain, predictions, sum, shown), 3)
        for wrong in (predictions[:-1], predictions + [0], [None] * len(domain)):
            with self.assertRaises(ValueError):
                audit(domain, wrong, sum, shown)
        # The depth check also verifies practice and validation inputs.
        with self.assertRaises(ValueError):
            audit(domain, predictions, sum)
        with self.assertRaises(ValueError):
            audit([(1,)], [True], sum)

    def test_truncated_or_unpaired_curricula_do_not_pass(self):
        curriculum = STUDY["curriculum"]
        for second in ('["one",null,1]', 'done', '["other",null,1]\ndone'):
            replies = iter(['["one",null,1]\ndone', second])
            with patch.dict(curriculum.__globals__, invoke=lambda *args: next(replies)):
                with self.assertRaises((RuntimeError, ValueError)):
                    curriculum(None, None)

    def test_each_driver_call_starts_empty_without_caller_environment(self):
        probe = ("import json, os; print(json.dumps([os.getcwd(), os.listdir(), "
                 "os.getenv('PI_SESSION_TOKEN'), os.getenv('PRIVATE_LABEL')]))")
        with patch.dict(os.environ, PI_SESSION_TOKEN="live", PRIVATE_LABEL="answer"):
            for _ in range(2):
                work, files, token, label = json.loads(STUDY["invoke"](sys.executable, "-I", "-S", "-c", probe))
                self.assertEqual((files, token, label), ([], None, None))
                self.assertFalse(Path(work).exists())

    def test_result_directories_must_be_fresh_and_outside_managed_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileExistsError):
                STUDY["prepare"](None, root, None)
            for folder in (".pi-profile", ".pi-checkpoints"):
                parent = root / folder
                parent.mkdir()
                paths = [parent]
                if os.name != "nt":
                    alias = root / ("link-" + folder)
                    alias.symlink_to(parent, target_is_directory=True)
                    paths.append(alias)
                for path in paths:
                    with self.assertRaisesRegex(ValueError, "managed Pi memory"):
                        STUDY["prepare"](None, path / "trial", None)
                self.assertEqual(list(parent.iterdir()), [])

    @unittest.skipUnless(PIC, "supply the native compiler")
    def test_detached_copies_replay_both_studies_and_their_controls(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "out") as tmp:
            stage = Path(tmp)
            driver = stage / ("reuse" + PIC.suffix)
            shutil.copyfile(ROOT / "examples/native/mindcore.pi", stage / "mindcore.pi")
            shutil.copyfile(MODULAR / "mind-reuse.pi", stage / "reuse.pi")
            subprocess.check_output([PIC, stage / "reuse.pi", driver], cwd=ROOT, timeout=120)
            for source, names in ((MODULAR, ["run.py", "heed-lessons.txt", "frozen-words.json"]),
                                  (ROUND7, ["r7_minduse.py", "r7_scores.py", "r7_cold2.json", "r7_warm2.json"])):
                folder = stage / source.name
                folder.mkdir()
                for name in names:
                    shutil.copyfile(source / name, folder / name)

            profile = stage / ".pi-profile"
            profile.mkdir()
            (profile / "active").write_bytes(b"1\n")
            (profile / "pi_vocab.txt").write_bytes(b"private\n")
            modular = [stage / MODULAR.name / "run.py", driver, "--commitment", STUDY["COMMITMENT"]]
            round7 = [stage / ROUND7.name / "r7_minduse.py", "--binary", driver]
            for command, reference, withheld in ((modular, MODULAR / "measured", 972),
                                                 (round7, ROUND7 / "r7_minduse_out", 34)):
                with self.subTest(study=reference.parent.name):
                    output = stage / reference.name
                    subprocess.check_output([sys.executable, "-I", "-S", "-O", *command, output.name],
                                            cwd=stage, env=dict(os.environ, PI_SESSION_TOKEN="stale"), timeout=180)
                    setup = read(output, "setup.json")
                    self.assertEqual((setup["training"], setup["validation"], setup["audit"]), (16, 12, withheld))
                    self.assertEqual(setup["library_sha256"], read(reference, "setup.json")["library_sha256"])
                    for task in STUDY["TASKS"]:
                        name = f"{task}-examples.json"
                        self.assertEqual(read(output, name), read(reference, name))
                    self.assertEqual(outcomes(output), outcomes(reference))
            self.assertEqual((profile / "pi_vocab.txt").read_bytes(), b"private\n")
            self.assertEqual({p.name for p in profile.iterdir()}, {"active", "pi_vocab.txt"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
