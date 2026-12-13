"""Check swapped input roles using fresh numeric questions and public readers."""
import json
from pathlib import Path
from random import Random
import subprocess
import sys
import unittest

from test_object_chat import ManagedChat


CHAT = ASK = SELF = None
if __name__ == "__main__":
    CHAT, ASK, SELF = (Path(p).resolve() for p in sys.argv[1:4])
    del sys.argv[1:4]


PATTERNS = (
    "blend {} vats using {} scoops", "polish {} gears with {} pads",
    "crate {} bolts in {} trays", "pack {} cases on {} shelves",
    "wrap {} rolls for {} stores", "print {} labels for {} parcels",
    "weave {} cloths with {} threads", "dry {} sheets for {} hours",
)


@unittest.skipUnless(CHAT and ASK and SELF, "supply native chat, ask and self")
class TransferRoles(ManagedChat):
    binary = CHAT

    def read(self, binary, question):
        args = [binary, "ask"] if binary == SELF else [binary]
        with self.store.session():
            return subprocess.check_output([*args, "Trace prediction: " + question],
                                           cwd=self.root, encoding="utf-8", timeout=45).strip()

    def trial(self, seed, challenge):
        rng = Random(seed)
        k = rng.randrange(6, 15)
        source, target = rng.sample(PATTERNS, 2)
        slopes = rng.sample(range(2, 12), 4)
        offsets = rng.sample(range(5, 26), 4)
        # Use different lines on every branch. The source drops at k,
        # while the target jumps up, even at the same response input.
        high, low = sorted(slopes[:2], reverse=True)
        upper, lower = sorted(offsets[:2], reverse=True)
        small, large = sorted(slopes[2:])
        start, end = sorted(offsets[2:])

        def first(a, b):
            return high*b + upper if a < k else low*b + lower

        def second(a, b):
            return small*a + start if b < k else large*a + end

        def examples(pattern, answer, fit, reserved):
            # Each branch gets one validation row after its fitting rows.
            return [f"Example: {pattern.format(a, b)} => {answer(a, b)}" for a, b in fit + reserved]

        source_fit = [(k-4, k+7), (k-2, 1), (k-1, k+2), (k, 1), (k+3, k+7), (k+5, k+2)]
        source_reserved = [(k-3, rng.randrange(2, k-1)), (k+1, rng.randrange(k+8, k+15))]
        b = rng.randrange(k+15, k+20)
        replies = self.chat(*examples(source, first, source_fit, source_reserved),
                            source.format(k-1, b), source.format(k, b))
        self.assertEqual(replies[-2:], [str(first(k-1, b)), str(first(k, b))])

        # Only the source observed k-1 and k. In the target those values
        # are never shown on the selector axis, even during validation.
        target_fit = [(2, k-3), (k+4, k-5), (2, k+2), (k+4, k+5)]
        target_reserved = [(rng.randrange(k+5, k+9), k-2), (rng.randrange(3, k), k+6)]
        self.chat(*examples(target, second, target_fit, target_reserved))
        seen = {a for a, _ in target_fit + target_reserved}
        xs = [rng.choice([a for a in range(1, k) if a not in seen]), rng.randrange(k+9, k+16)]
        probes = [(x, y) for x in xs for y in (k-1, k)]
        self.assertTrue(set(probes).isdisjoint(target_fit + target_reserved))
        questions = [target.format(*p) for p in probes]
        answers = [second(*p) for p in probes]
        observations = self.state.parent / "demonstrations.txt"
        before = observations.read_bytes()
        replies = self.chat(*questions, "Trace prediction: " + questions[-1])
        self.assertEqual(replies[:-1], list(map(str, answers)))

        origin, copy = (name.format("@a", "@b") for name in (source, target))
        traces = [json.loads(self.read(SELF, q)) for q in questions]
        for q, point, expected, trace in zip(questions, probes, answers, traces):
            self.assertEqual((trace["question"], trace["answer"]), (q, expected))
            self.assertEqual(trace["steps"], [[copy, list(point), expected]])
            self.assertEqual(trace["sources"][origin]["count"], 8)
            transferred = trace["sources"][copy]
            self.assertEqual((transferred["count"], transferred["basis"], transferred["basis_order"]),
                             (6, origin, [1, 0]))
        self.assertEqual(json.loads(replies[-1]), traces[-1])
        self.assertEqual(json.loads(self.read(ASK, questions[-1])), traces[-1])
        self.assertEqual(observations.read_bytes(), before)

        # Challenge an existing training observation or introduce a new
        # counterexample away from all the crossover questions.
        if challenge == "source":
            pattern, answer, point = source, first, source_fit[0]
        elif challenge == "target":
            pattern, answer, point = target, second, target_fit[0]
        else:
            pattern, answer, point = target, second, (k+18, k+3)
        _, direct = self.chat(f"Example: {pattern.format(*point)} => {answer(*point)+1}",
                              "Trace prediction: " + questions[0])
        refusal = self.read(SELF, questions[0])
        self.assertIn("cannot verify", refusal)
        self.assertEqual(self.read(ASK, questions[0]), refusal)
        self.assertEqual(direct, refusal)
        if challenge != "source":
            self.assertEqual(json.loads(self.read(SELF, source.format(k, b)))["answer"], first(k, b))

    def test_source_correction_withdraws_the_transfer(self):
        self.trial(51, "source")

    def test_target_correction_preserves_the_source(self):
        self.trial(113, "target")

    def test_fresh_counterexample_invalidates_a_borrowed_threshold(self):
        self.trial(193, "new")


if __name__ == "__main__":
    unittest.main(verbosity=2)
