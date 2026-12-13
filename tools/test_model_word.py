"""A frozen arithmetic word, a real Mind checkpoint and a profile rollback.

Use an isolated profile. The archived driver deliberately activates selected
words for a controlled test. This is independent of Mind's nightly pruning.
"""
import hashlib
import itertools
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest

from test_object_chat import ManagedChat


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "research/eating/pi-mind-reuse"
COMPILER = CHAT = MIND = None
if __name__ == "__main__" and len(sys.argv) >= 4:
    COMPILER, CHAT, MIND = (Path(sys.argv.pop(1)).resolve() for _ in range(3))


@unittest.skipUnless(COMPILER and CHAT and MIND, "supply compiler, chat and Mind")
class ModelWord(ManagedChat):
    binary = CHAT

    def test_verified_composition_survives_restart_and_respects_rollback(self):
        from test_profile_checkpoint import native_value

        # Same relative imports as examples/native, with no production job.
        folder = tempfile.TemporaryDirectory(dir=ROOT / "out")
        self.addCleanup(folder.cleanup)
        stage = Path(folder.name)
        shutil.copyfile(ROOT / "examples/native/mindcore.pi", stage / "mindcore.pi")
        shutil.copyfile(STUDY / "mind-reuse.pi", stage / "reuse.pi")
        driver = stage / ("reuse" + MIND.suffix)
        subprocess.check_output([COMPILER, stage / "reuse.pi", driver], cwd=ROOT, timeout=90)
        research = runpy.run_path(str(STUDY / "run.py"))
        record = json.loads((STUDY / "frozen-words.json").read_text())
        frozen = STUDY.parent / "pi-cold-interventions/frozen-interventions.json"
        self.assertEqual(hashlib.sha256(frozen.read_bytes()).hexdigest(), record["source_sha256"])
        commitments = json.loads(frozen.read_bytes())
        self.assertEqual({str(i) for i in range(2, 10)}, set(commitments))
        for donor in commitments.values():
            self.assertEqual(donor["words"], record["words"])
        call = research["invoke"]
        predict = research["predictions"]
        examples = STUDY / "measured/increment-examples.json"
        domain = list(itertools.product(range(11), repeat=3))
        truth = [research["law"](xs) for xs in domain]
        self.chat("Body episode 1 0 1", "Checkpoint Pi")
        body = self.state.read_bytes()
        profile = self.state.parent
        vocab = profile / "pi_vocab.txt"
        checkpoint = profile / "pi_mind.state"
        genome = profile / "pi.genome"

        # Test both candidates before copying anything into the profile.
        for decoy in (True, False):
            word = stage / "word.txt"
            word.write_bytes(research["prefix_word"](record["words"], decoy=decoy).encode())
            trial = stage / "pair.txt"
            call(driver, "prepare", STUDY / "heed-lessons.txt", word, trial)
            answers = predict(driver, trial, ["w", 1, [["v", "x"]]], 11, stage)
            self.assertEqual(answers == truth, not decoy)
            if decoy:
                self.assertIsNone(json.loads(call(driver, "search", trial, examples, "on", "on"))[0])
        self.assertFalse(vocab.exists())
        with self.store.session():
            vocab.write_bytes(trial.read_bytes())
            genome.write_bytes(b"days 1\nattempts 0\ncap 40\nshards 1\ndreams 0\nnightwords 0\n")

        for day in (2, 3):
            with self.store.session():
                subprocess.check_output([MIND, vocab, "full", "nodream", genome, "-"],
                                        cwd=self.root, timeout=90)
                value = native_value(checkpoint.read_text())
                self.assertEqual((value["day"], value["phase"]), (day, "day"))
                saved = value["state"]
                self.assertEqual(saved["active"]["lists"], [0, 0])
                self.assertEqual(len(saved["lib"]), 2)
                self.assertEqual(vocab.read_bytes(), trial.read_bytes())

        # Reopen the persisted words. At the same budget, neither alone
        # suffices. Audit the combination beyond the 28 search examples.
        with self.store.session():
            for flags in (("off", "off"), ("on", "off"), ("off", "on")):
                self.assertIsNone(json.loads(call(driver, "search", vocab, examples, *flags))[0])
            tree = json.loads(call(driver, "search", vocab, examples, "on", "on"))[0]
            self.assertEqual(tree, ["w", 1, [["w", 0, [["v", "x"]]]]])
            actual = predict(driver, vocab, tree, 10, stage)
            expected = [research["task_answer"]("increment", xs)
                        for xs in itertools.product(range(10), repeat=3)]
            self.assertEqual(actual, expected)
        self.chat("Rollback Pi")
        self.assertEqual(self.state.read_bytes(), body)
        self.assertFalse(vocab.exists())
        self.assertFalse(checkpoint.exists())
        self.assertFalse(genome.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
