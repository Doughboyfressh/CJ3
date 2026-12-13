"""Real Mind processes reconcile local word addresses across managed restarts."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import unittest

from test_object_chat import ManagedChat


MIND = SERVICE = CHAT = None
if __name__ == "__main__" and len(sys.argv) >= 4:
    MIND, SERVICE, CHAT = (Path(sys.argv.pop(1)).resolve() for _ in range(3))

SUM = "L I sum p0"
SQUARE = "I I * p0 p0"
PACK = "L I * + head p0 last p0 last p0"
VM_WORDS = [SQUARE, "I I + w0 p0 1", "I I * w1 p0 2"]
HOST_WORDS = [SUM, SQUARE, "I I + w1 p0 1"]
POINTS = [(2, 3), (3, 4), (4, 2), (5, 3), (6, 4), (7, 2)]


@unittest.skipUnless(MIND and SERVICE and CHAT, "supply mind, mindsvc and chat")
class WordExchange(ManagedChat):
    binary = CHAT

    def setUp(self):
        super().setUp()
        self.profile = self.state.parent
        self.out = self.root / "out"
        self.genome = self.profile / "pi.genome"
        self.vocab = self.profile / "pi_vocab.txt"
        self.host_state = self.profile / "pi_mind.state"
        self.image = self.profile / "pi_softwell.swssd"
        self.host_words = self.profile / "pi_host.words"
        self.vm_words = self.profile / "pi_softwell.words"
        self.configure(0)

    def configure(self, nightwords):
        settings = f"days 1\nattempts 0\ncap 40\nshards 1\ndreams 0\nnightwords {nightwords}\n"
        self.genome.write_bytes(settings.encode())

    def run_native(self, *args):
        result = subprocess.run(args, cwd=self.root, text=True, capture_output=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout

    def snapshot(self, owner, source, projection):
        from test_profile_checkpoint import native_value

        data = native_value(projection.read_text())
        self.assertEqual((data["version"], data["owner"]), (1, owner))
        self.assertEqual(data["source"], hashlib.sha256(source.read_bytes()).hexdigest())
        return data

    def host(self, expected, lessons="-"):
        from test_profile_checkpoint import native_value

        with self.store.session():
            trace = self.out / "wake.trace"
            self.run_native(MIND, self.vocab, "full", "nodream", self.genome, lessons, trace)
            self.wake = json.loads(trace.read_text().splitlines()[0])
            self.assertEqual(self.wake["lib0"], expected)
            self.assertEqual(self.vocab.read_text().splitlines(), expected)
            state = native_value(self.host_state.read_text())["state"]
            snapshot = self.snapshot("host", self.host_state, self.host_words)
            self.assertEqual(snapshot["lib"], state["lib"])
            self.assertEqual(snapshot["active"], state["active"])
            return state

    def service(self, expected):
        with self.store.session():
            self.run_native(SERVICE)
            self.assertEqual((self.out / "mindsvc-final-lib.txt").read_text().splitlines(), expected)
            snapshot = self.snapshot("softwell", self.image, self.vm_words)
            self.assertEqual(len(snapshot["lib"]), len(expected))
            return snapshot

    def reload_image(self, expected, certified):
        # The explicit load command reads the registry and checkpoint from
        # the image. It has no managed session and cannot merge at wake.
        original = self.image.read_bytes()
        self.run_native(SERVICE, "load", self.image)
        self.assertEqual(self.image.read_bytes(), original)
        self.assertEqual((self.out / "mindsvc-load-lib.txt").read_text().splitlines(), expected)
        report = (self.out / "mindsvc-load-report.txt").read_text().splitlines()
        self.assertIn(f"library words {len(expected)}", report)
        self.assertIn(f"registry words {certified}", report)

    def test_vm_first_heed_lesson_correction_and_rollback(self):
        lesson = self.profile / "chat_lessons.txt"
        increment = "L L map + e 1 p0"
        square = "L L map * e e p0"
        learned = self.chat("The sum of brim for 2 and 3 is 7.",
                            "The product of brim for 2 and 3 is 12.")
        self.assertIn("Learned brim", learned[-1])
        self.assertFalse(self.host_state.exists())
        self.service([increment])
        self.assertFalse(self.vocab.exists())
        self.assertIn("lesson: word brim", (self.out / "mindsvc-diary.txt").read_text())
        self.host([increment], lesson)
        self.assertEqual(self.wake["active0"]["lists"], [1])
        self.chat("Checkpoint Pi")

        # The completed image must see the correction before the host runs.
        # The previous arithmetic operation keeps its ID and sleeps unless
        # another memory still uses it. A lesson has no package certificate.
        corrected = self.chat("The sum of brim for 2 and 3 is 13.",
                              "The product of brim for 2 and 3 is 36.")
        self.assertIn("Learned brim", corrected[-1])
        self.service([increment, square])
        self.reload_image([increment, square], certified=0)
        self.host([increment, square], lesson)
        self.assertEqual(self.wake["active0"]["lists"], [0, 1])
        self.chat("Rollback Pi")
        self.service([increment])
        self.host([increment], lesson)
        self.assertEqual(self.wake["active0"]["lists"], [1])

    def test_incomplete_or_damaged_observations_cannot_teach_either_worker(self):
        lesson = self.profile / "chat_lessons.txt"
        records = b"heed1 brim sum 2,3 7\nheed1 brim product 2,3 12"
        question = "What is the product of brim for 2 and 3?"
        for damaged in (records, records + b"\nheed1 brim product 2,3 ?\n",
                        records + b"\nheed2 turn grid 1,2/3 2,1\n"):
            with self.subTest(damaged=damaged):
                lesson.write_bytes(damaged)
                self.assertIn("incomplete lesson", self.chat(question)[0])
                self.service([])
                self.host([], lesson)
                self.assertEqual(lesson.read_bytes(), damaged)
        # A completed grid record can share the journal without becoming
        # a scalar law. The corrected word becomes usable on both sides.
        lesson.write_bytes(records + b"\nheed2 turn grid 1,2/3,4 2,1/4,3\n")
        self.assertTrue(self.chat(question)[0].startswith("12"))
        expected = ["L L map + e 1 p0"]
        self.host(expected, lesson)
        self.service(expected)

    def test_peer_alternative_removes_support_before_practice_but_keeps_heed(self):
        # Fork two real histories. Only the image knows how to select
        # the last item. The host can select the first and increment all.
        head, last = "L I head p0", "L I last p0"
        increment = "L L map + e 1 p0"
        self.chat("Checkpoint Pi")
        self.vocab.write_bytes(last.encode())
        self.service([last])
        image, projection = self.image.read_bytes(), self.vm_words.read_bytes()
        self.chat("Rollback Pi")

        self.vocab.write_bytes(head.encode())
        lesson = self.profile / "chat_lessons.txt"
        samples = [f"Example: batch {i} with 2 plus {i} => {i+1}" for i in range(1, 9)]
        self.chat("The sum of brim for 2 and 3 is 7.",
                  "The product of brim for 2 and 3 is 12.", *samples)
        task = "chat:batch @a with @b plus @c"
        before = self.host([head, increment], lesson)
        self.assertIn(task, before["episodes"])
        self.assertEqual(before["active"]["lists"], [1, 1])

        # Both chains now fit the observations but disagree on new inputs.
        # The first selector loses its only support. Brim is still taught.
        self.image.write_bytes(image)
        self.vm_words.write_bytes(projection)
        after = self.host([head, increment, last], lesson)
        self.assertNotIn(task, [row[0] for row in self.wake["epi0"]])
        self.assertEqual(self.wake["active0"]["lists"], [0, 1, 0])
        self.assertNotIn(task, after["episodes"])
        self.assertEqual(after["memory_restored"], 0)
        self.assertEqual(after["memory_rejected"], 1)
        self.assertEqual(after["checkpoint_rejected"], 1)

    def test_nested_aliases_recall_one_program_at_different_addresses(self):
        # Two local selectors reference different copies of the same
        # increment. The image receives only one copy of each definition.
        inc = "I I + p0 1"
        selector = "L I w0 head p0"
        words = [inc, inc, selector, "L I w1 head p0"]
        self.vocab.write_bytes("\n".join(words).encode())
        pattern = "batch @a with @b plus @c"
        task = "chat:" + pattern
        recent = "What did you learn recently?"
        self.chat("Body episode 4 0 1",
                  *(f"Example: batch {i} with 2 plus 5 => {i+1}" for i in range(1, 9)))
        self.assertIn(pattern, self.inspect(recent)[0])
        for _ in range(2):
            state = self.host(words)
            self.assertEqual(state["episodes"], {task: ["w", 2, [["v", "x"]]]})
            self.assertEqual(state["active"]["lists"], [1, 0, 1, 0])
            peer = self.service([inc, selector])
            self.assertEqual(peer["active"]["lists"], [1, 1])
            row = json.loads((self.out / "mindsvc-final-episodes.txt").read_text())
            self.assertEqual(row[:2], [task, ["w", 1, [["v", "x"]]]])
        self.assertIn(pattern, self.inspect(recent)[0])

    def test_older_duplicate_call_keeps_local_history_at_wake(self):
        inc = "I I + p0 1"
        words = [inc, inc, "L I w0 head p0", "L I w1 head p0"]
        self.vocab.write_bytes("\n".join(words).encode())
        task = "chat:batch @a with @b plus @c"
        self.chat("Body episode 4 0 1",
                  *(f"Example: batch {i} with 2 plus 5 => {i+1}" for i in range(1, 9)))
        # The journal selects w2 today. The original w3 has the same
        # meaning through its own dependency, so its age and uses survive.
        row = [task, ["w", 3, [["v", "x"]]], "lists", 5, 4, 7, 2]
        (self.profile / "pi_episodes.txt").write_bytes(json.dumps(row).encode())
        state = self.host(words)
        self.assertEqual(self.wake["epi0"], [row])
        self.assertEqual(state["episodes"][task], row[1])
        self.assertEqual(state["active"]["lists"], [0, 1, 0, 1])
        self.assertEqual(state["episode_age"][task], 8)
        self.host(words)
        self.assertEqual(self.wake["epi0"], [[*row[:5], 8, 2]])

    def test_divergent_local_indices_nested_calls_and_profile_rollback(self):
        self.chat("Body episode 1 0 1", "Checkpoint Pi")
        self.vocab.write_bytes("\n".join(VM_WORDS).encode())
        self.host(VM_WORDS)
        self.service(VM_WORDS)
        image, projection = self.image.read_bytes(), self.vm_words.read_bytes()

        # Start a second history where w0 means sum and w1 means square.
        # Both sides start with complete checkpoints written by real jobs.
        self.chat("Rollback Pi")
        self.assertFalse(self.vm_words.exists())
        self.assertFalse(self.host_words.exists())
        self.vocab.write_bytes("\n".join(HOST_WORDS).encode())
        records = [["sum", ["w", 0, [["v", "x"]]], "lists", 5, 4, 0, 0],
                   ["x^2 + 1", ["w", 2, [["v", "x"]]], "numbers", 1, 1, 0, 0]]
        (self.profile / "pi_episodes.txt").write_bytes("\n".join(map(json.dumps, records)).encode())
        original = self.host(HOST_WORDS)
        self.assertEqual(original["episodes"], {r[0]: r[1] for r in records})
        self.chat("Body visit 2", "Checkpoint Pi")
        body, checkpoint = self.state.read_bytes(), self.host_state.read_bytes()
        self.image.write_bytes(image)
        self.vm_words.write_bytes(projection[:-1])
        self.host(HOST_WORDS)
        self.vm_words.write_bytes(projection)

        # Translate w1 to w2 before checking the identity of the nested
        # definition. Only the double and the sum are new to either side.
        host = HOST_WORDS + ["I I * w2 p0 2"]
        vm = VM_WORDS + [SUM]
        for _ in range(2):
            current = self.host(host)
            self.assertEqual(current["episodes"], original["episodes"])
            self.assertEqual(current["active"]["lists"], [1, 0, 0, 0])
            self.assertEqual(current["active"]["numbers"], [0, 1, 1, 0])
            peer = self.service(vm)
            self.assertEqual(peer["active"]["lists"], [0, 0, 0, 0])
            self.assertEqual(peer["active"]["numbers"], [0, 0, 0, 0])
        self.reload_image(vm, certified=0)
        self.chat("Rollback Pi")
        self.assertEqual(self.state.read_bytes(), body)
        self.assertEqual(self.host_state.read_bytes(), checkpoint)
        self.assertFalse(self.image.exists())
        self.assertFalse(self.vm_words.exists())
        self.host(HOST_WORDS)

    def test_stale_generation_and_disagreeing_legacy_library_are_ignored(self):
        self.vocab.write_bytes(SQUARE.encode())
        self.host([SQUARE])
        old = self.host_words.read_bytes()
        self.host([SQUARE])
        fresh = self.host_words.read_bytes()
        self.assertNotEqual(fresh, old)
        self.host_words.write_bytes(old)
        self.service([])
        # A valid envelope plus a matching flat vocabulary still cannot
        # replace the operation recorded in the source checkpoint.
        def checksum(blob):
            return str(list(struct.unpack(">8I", hashlib.sha256(blob).digest()))).encode()

        header, digest, payload = fresh.split(b"\n")
        self.assertEqual(checksum(payload), digest)
        altered = payload.replace(b'["t",[42]]', b'["t",[43]]')  # * changed to +
        self.assertNotEqual(altered, payload)
        self.host_words.write_bytes(b"\n".join((header, checksum(altered), altered)))
        self.vocab.write_bytes(b"I I + p0 p0")
        self.service([])
        self.host_words.unlink()
        self.vocab.write_bytes(SUM.encode())
        self.service([])
        self.vocab.write_bytes(SQUARE.encode())
        self.service([SQUARE])
        self.reload_image([SQUARE], certified=0)

    def test_vm_admission_after_dormant_import_returns_to_chat(self):
        # A dormant host word occupies slot zero. A word learned by the
        # virtual machine should receive the first real package certificate.
        self.configure(1)
        self.vocab.write_bytes(SQUARE.encode())
        tasks = [("pack {a} crates with {b} extras", lambda a, b: (a+b)*b),
                 ("ship {a} pallets with {b} bundles", lambda a, b: (a+b)*b+a),
                 ("stack {a} boxes with {b} tiers", lambda a, b: (a+b)*b*a)]
        for phrase, fn in tasks:
            turns = [f"Example: {phrase.format(a=a, b=b)} => {fn(a,b)}" for a, b in POINTS]
            self.assertEqual(self.chat(*turns, phrase.format(a=11, b=7))[-1], str(fn(11, 7)))
        peer = self.service([SQUARE, PACK])
        self.assertEqual(peer["active"]["lists"], [0, 1])
        self.reload_image([SQUARE, PACK], certified=1)

        # Withhold only the VM projection while teaching a new task.
        # The old discovery cache and old demonstrations cannot help.
        (self.profile / "cognition.txt").unlink()
        (self.profile / "demonstrations.txt").write_bytes(b"")
        self.configure(0)
        projection = self.vm_words.read_bytes()
        self.vm_words.unlink()
        training = [f"Example: send {a} parcels with {b} cushions => {(a+b)*b+a}" for a, b in POINTS]
        query = "send 11 parcels with 7 cushions"
        self.assertIn("No verified program fits", self.chat(*training, query)[-1])
        self.vm_words.write_bytes(projection)
        original = self.image.read_bytes()
        self.assertEqual(self.chat(query)[0], "137")
        self.assertEqual(self.image.read_bytes(), original)
        self.assertEqual(self.vocab.read_bytes(), SQUARE.encode())
        state = self.host([SQUARE, PACK])
        task = "chat:send @a parcels with @b cushions"
        # The peer's active bit grants no authority. This host earns use
        # of the new candidate when it rewrites its own verified episode.
        self.assertFalse(self.wake["active0"]["lists"][1])
        self.assertIn(["w", 1, [["v", "x"]]], state["episodes"][task][2])
        self.assertEqual(state["active"]["lists"], [0, 1])
        self.assertEqual(self.chat("send 17 parcels with 9 cushions")[0], "251")
        self.chat("Checkpoint Pi", "Example: send 2 parcels with 3 cushions => 999")
        self.assertNotEqual(self.chat(query)[0], "137")
        withdrawn = self.host([SQUARE, PACK])
        self.assertNotIn(task, [row[0] for row in self.wake["epi0"]])
        self.assertEqual(self.wake["active0"]["lists"], [0, 0])
        self.assertNotIn(task, withdrawn["episodes"])
        self.assertEqual(withdrawn["active"]["lists"], [0, 0])
        self.chat("Rollback Pi")
        self.assertEqual(self.chat(query)[0], "137")


if __name__ == "__main__":
    unittest.main(verbosity=2)
