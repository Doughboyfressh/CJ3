"""Independently check word meanings, guest destinations and physical visits."""
from itertools import combinations, permutations, product
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

if __package__:
    from .test_sense_transfer import fixture, probe
else:
    from test_sense_transfer import fixture, probe


CHECK = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None
WORDS = ("tor", "lavo", "pim", "ska")
STATIONS = range(1, 13)


def query(rows):
    replies = []
    with tempfile.TemporaryDirectory() as root:
        for offset in range(0, len(rows), 2048):
            batch = rows[offset:offset + 2048]
            lines = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in batch)
            out = subprocess.check_output([CHECK], input=lines, text=True, cwd=root, timeout=60)
            results = list(map(json.loads, out.splitlines()))
            if len(results) != len(batch):
                raise AssertionError((len(results), len(batch)))
            replies.extend(results)
        if list(Path(root).iterdir()):
            raise AssertionError("Station checks wrote to the temporary profile")
    return replies


def meaning(dictionary, words):
    # Negative values name directions, positive ones name strides.
    a, b = sorted(dictionary[w] for w in words)
    return (-a, b) if a < 0 < b else None


def visit(origin, kind, delta, prior, target, load):
    """Predict the observed frames, starting with the previous lift."""
    start = fixture(origin, kind, delta, 0)
    tick = origin + 6 + int(origin >= 3)
    event, raised = "exhausted", 0
    if prior:
        start, raised = probe(start, 4 * prior + 3)
        tick += 5
        event = "lifted" if raised else "overload"
    (energy, heat, fatigue), strength, original = start
    x, crate, contact = origin - 1, origin, 1
    frames = []

    def record(action, outcome, effort=0, up=0):
        visible = crate if abs(crate - x) <= 4 else None
        frames.append([action, tick + len(frames), x, visible, energy, heat, fatigue,
                       effort, outcome, up, contact])

    def recover(before_grip=False):
        nonlocal energy, heat, fatigue
        extra = int(before_grip)
        while energy - extra < 50 or heat + extra > 35 or fatigue + extra > 25:
            energy, heat, fatigue = min(100, energy + 30), max(20, heat - 12), max(0, fatigue - 30)
            record("rest", "rested")

    record("lift", event, prior or original, raised)
    if raised:
        record("lower", "lowered")
        record("release", "released")
    contact = 0
    record("retract", "retracted")
    # On a leftward trip the new crate would obstruct the final stride.
    # It appears only after the walker has passed its cell.
    direction = 1 if target >= origin else -1
    if direction > 0:
        crate = target
    for _ in range(abs(target - origin)):
        recover()
        x += direction
        energy, heat, fatigue = energy - 2, heat + 1, fatigue + 2
        record("right" if direction > 0 else "left", "walked")
    crate = target
    recover()
    contact = 1
    energy, heat, fatigue = energy - 2, heat + 1, fatigue + 2
    record("reach", "touched")
    recover(before_grip=True)
    energy, heat, fatigue = energy - 1, heat + 1, fatigue + 1
    record("grip", "gripped")
    cost = 2 + 2 * load
    energy, heat, fatigue = energy - cost, heat + (cost + 2) // 3, fatigue + cost + load
    record("lift", "lifted" if load <= strength else "overload", load, int(load <= strength))
    return [target, load, frames]


@unittest.skipUnless(CHECK, "supply the native stationcheck executable")
class StationTransfer(unittest.TestCase):
    def compare(self, rows, expected):
        self.assertEqual(len(rows), len(expected))
        for row, actual, wanted in zip(rows, query(rows), expected):
            self.assertEqual(actual, wanted, row)

    def test_every_small_dictionary_and_lesson_set(self):
        # Include synonyms among the 256 dictionaries. Precompute which
        # dictionaries support each possible demonstration.
        pairs = list(combinations(WORDS, 2))
        worlds = [dict(zip(WORDS, labels)) for labels in product((-1, -2, 1, 2), repeat=4)]
        support = {}
        for pair, move in product(pairs, (-2, -1, 1, 2)):
            label = (1 if move < 0 else 2, abs(move))
            support[(*pair, 5, 5 + move)] = {
                i for i, world in enumerate(worlds) if meaning(world, pair) == label}
        requests, expected = [], []
        for count in range(4):
            for lessons in combinations(support, count):
                possible = set(range(len(worlds)))
                for lesson in lessons:
                    possible.intersection_update(support[lesson])
                requests.append(["consistent", lessons])
                expected.append(int(bool(possible)))
                for pair in pairs:
                    # The query itself requires opposite roles. Abstain if
                    # no dictionary parses it or valid dictionaries disagree.
                    answers = {meaning(worlds[i], pair) for i in possible} - {None}
                    requests.append(["meaning", lessons, pair])
                    expected.append(list(answers.pop()) if len(answers) == 1 else None)
        self.assertEqual(len(requests), 2325 * 7)
        self.compare(requests, expected)

    def test_unseen_pair_under_every_renaming_and_word_order(self):
        requests = []
        for left, right, short, far in permutations(WORDS):
            lessons = [(left, short, 4, 3), (right, short, 3, 4), (left, far, 12, 1)]
            for flips in product((False, True), repeat=3):
                rows = [[b, a, x, y] if flip else [a, b, x, y]
                        for (a, b, x, y), flip in zip(lessons, flips)]
                for pair in ((right, far), (far, right)):
                    requests.append(["meaning", rows, pair])
        self.compare(requests, [[2, 11]] * len(requests))

    def test_disconnected_ambiguity_and_contradictions(self):
        a, b, c, d = WORDS
        rows = [[a, b, 6, 5], [c, d, 6, 8]]
        same = [rows[0], [c, d, 9, 8]]
        broken = rows + [[c, d, 6, 7]]
        self.compare([["meaning", rows, [a, c]], ["meaning", same, [a, c]],
                      ["meaning", rows, [a, "new"]], ["consistent", broken],
                      ["meaning", broken, [a, b]], ["consistent", [rows[0]] * 64],
                      ["consistent", [rows[0]] * 65]],
                     [None, [1, 1], None, 0, None, 1, 0])

    def test_long_chain_in_either_chronological_order(self):
        # Even indices name directions, odd indices name distances. Every
        # pair of neighbors shares one word with the next demonstration.
        words = [f"word{i}" for i in range(65)]
        rows = []
        for i in range(64):
            left = (i + i % 2) % 4 == 0
            distance = (i // 2) % 11 + 1
            old, new = (12, 12 - distance) if left else (1, 1 + distance)
            rows.append([words[i], words[i + 1], old, new])
        for lessons in (rows, rows[::-1]):
            self.compare([["consistent", lessons], ["meaning", lessons, [words[63], words[0]]],
                          ["meaning", lessons, [words[0], words[64]]]],
                         [1, [1, 10], None])

    def test_all_guest_destinations(self):
        rows, expected = [], []
        for at, action, stride in product(STATIONS, (1, 2), range(1, 12)):
            destination = at - stride if action == 1 else at + stride
            rows.append(["policy", at, action, stride])
            expected.append(dict(target=destination if destination in STATIONS else 0, steps=10))
        self.compare(rows, expected)

    def test_continuous_motion(self):
        # All origin/destination pairs after a heavy failure, a successful
        # cargo lift and a rested overload. Test both lift outcomes at arrival.
        cases = [[origin, kind, delta, prior, target, load]
                 for origin, target in product(STATIONS, repeat=2)
                 for kind, delta, prior, load in ((2, 5, 0, 6), (1, 3, 2, 6),
                                                  (1, 5, 6, 1), (0, 1, 6, 6))]
        self.compare([["visit", *args] for args in cases], [visit(*args) for args in cases])

    def test_malformed_requests(self):
        bad = [None, {}, [], ["a"], ["a", "b", 5], ["a", "a", 5, 6], ["a", "", 5, 6],
               ["a", "b", 5, 5], [1, "b", 1, 2], ["a", "b", 0, 1], ["a", "b", 12, 13]]
        self.compare([["consistent", [row]] for row in bad], [0] * len(bad))
        rows = [["meaning", [["a", "b", 3, 5]], pair] for pair in
                (None, [], "a b", ["a"], ["a", "a"], ["a", "b", "c"], [1, "b"])]
        for i, limits in enumerate(((0, 13), (0, 3), (0, 12)), 1):
            for value in (*limits, "1", 1.5, None):
                row = ["policy", 4, 1, 2]
                row[i] = value
                rows.append(row)
        rows += [["visit", 3, 0, 1, 0, target, load] for target, load in
                 ((0, 1), (13, 1), (2, 0), (2, 7), (2, "1"), (None, 1))]
        self.compare(rows, [None] * len(rows))


if __name__ == "__main__":
    unittest.main()
