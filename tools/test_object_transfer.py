"""Compare Pi's observations and searches with an independent crate simulation."""
from itertools import permutations
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


CHECK = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None
STATIONS = range(1, 13)


def query(rows):
    data = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows)
    with tempfile.TemporaryDirectory() as folder:
        output = subprocess.check_output([CHECK], input=data, encoding="utf-8", cwd=folder, timeout=90)
        if list(Path(folder).iterdir()):
            raise AssertionError("Object checks wrote to the temporary profile")
    replies = list(map(json.loads, output.splitlines()))
    if len(replies) != len(rows):
        raise AssertionError(f"Expected {len(rows)} replies, got {len(replies)}")
    return replies


# Index the fixture by station number. The marks are independent of location.
MARK = dict(zip(STATIONS, (8, 3, 11, 6, 1, 9, 4, 12, 5, 2, 10, 7)))


def view(seen, names=None, hints=None):
    return dict(seen=[seen.get(at, 0) for at in STATIONS],
                names=names or {}, hints=[(hints or {}).get(mark, 0) for mark in STATIONS])


def nearest(at, checked):
    return min(set(STATIONS) - set(checked) - {at},
               key=lambda station: (abs(station - at), station), default=0)


def search_paths(away, home, replacement, target):
    # The remembered location is tried first. The optional clue is the
    # previous station of the mark seen there, even if it proves wrong.
    for path in ([away, home], [away, home, replacement]):
        while path[-1] != target:
            station = nearest(path[-1], path)
            if not station:
                raise AssertionError(path)
            path.append(station)
        yield path


@unittest.skipUnless(CHECK, "supply the native objectcheck executable")
class ObjectTransfer(unittest.TestCase):
    def compare(self, cases):
        for (commands, expected), actual in zip(cases, query([row for row, _ in cases])):
            self.assertEqual(actual, expected, commands)

    def test_contacts_reveal_one_mark_at_a_time(self):
        cases = []
        for at in STATIONS:
            label = {"箱": MARK[at]}
            seen = {at: MARK[at]}
            cases.append(([["view"], ["touch", at], ["view"], ["call", at, "箱"],
                           ["touch", at], ["view"], *[["where", mark] for mark in STATIONS]],
                          [view({}), view(seen), view(seen, label),
                           *[at if mark == MARK[at] else 0 for mark in STATIONS]]))
        self.compare(cases)

    def test_every_exchange_with_two_known_marks(self):
        cases = []
        for a, b in permutations(STATIONS, 2):
            x, y = MARK[a], MARK[b]
            names = {"caja": x, "箱": x, "box": y}
            original = view({a: x, b: y}, names)
            # The second location is only a guess until touched. Even a
            # previously returned view must survive later observations intact.
            cases.append(([["touch", a], ["call", a, "caja"], ["call", a, "箱"],
                           ["touch", b], ["call", b, "box"], ["view"], ["swap", a, b],
                           ["view"], ["where", x], ["touch", a], ["view"], ["where", x],
                           ["next", x, a, [a]], ["touch", b], ["view"], ["where", x]],
                          [original, original, a, view({a: y}, names, {x: b}), 0,
                           b, view({a: y, b: x}, names), b]))
        self.compare(cases)

    def test_unobserved_destination_never_shortcuts_search(self):
        cases = []
        for home, away, hidden in permutations(STATIONS, 3):
            mark = MARK[home]
            commands = [["touch", home], ["call", home, "caja"], ["touch", away],
                        ["swap", home, hidden], ["view"], ["next", mark, away, [away]]]
            known = {home: mark, away: MARK[away]}
            expected = [view(known, {"caja": mark}), home]
            # The observer knows the old location but has never touched the
            # replacement. Compute a blind route and check every native choice.
            checked = [away]
            at = home
            while at != hidden:
                checked.append(at)
                commands.extend([["touch", at], ["where", mark], ["next", mark, at, checked.copy()]])
                at = nearest(at, checked)
                self.assertNotEqual(at, 0)
                expected.extend([0, at])
            commands.extend([["touch", hidden], ["where", mark]])
            cases.append((commands, [*expected, hidden]))
        self.assertEqual(len(cases), 1320)
        self.compare(cases)

    def test_three_crate_cycles_disprove_the_swap_hint(self):
        cases = []
        for a, b, c in permutations(STATIONS, 3):
            x, y, z = MARK[a], MARK[b], MARK[c]
            # The same initial contradiction as a single exchange. B now
            # holds Z, so the proposed location of X must be withdrawn.
            commands = [["touch", a], ["touch", b], ["touch", c],
                        ["swap", a, b], ["swap", b, c], ["touch", a], ["view"],
                        ["next", x, a, [a]], ["touch", b], ["view"], ["where", x],
                        ["next", x, b, [a, b]], ["touch", c], ["view"]]
            expected = [view({a: y, c: z}, hints={x: b}), b, view({a: y, b: z}), 0,
                        nearest(b, [a, b]), view({a: y, b: z, c: x})]
            cases.append((commands, expected))
        self.compare(cases)

    def test_checked_locations_and_exhaustion(self):
        cases = []
        for at in STATIONS:
            mark = MARK[at]
            checked = [station for station in STATIONS if station != at]
            cases.append(([["touch", at], ["next", mark, at, []], ["next", mark, at, [at]],
                           ["next", mark, at, list(STATIONS)], ["next", MARK[1 + at % 12], at, checked]],
                          [at, nearest(at, [at]), 0, 0]))
        self.compare(cases)

    def test_paired_search_distances(self):
        # Sample every distinct placement of the observer, the remembered
        # target, and the other one or two crates involved in an exchange.
        # Both arms see the same contacts. Charge only the search itself.
        # Columns count searches, destinations touched and strides walked.
        # Record both the full planner sweep and the subset permitted by
        # the chat simulator's four-cell visibility rule.
        for size, totals, hidden in (
                (3, [[1320, 8580, 15640], [1320, 2640, 11440]],
                 [[246, 1422, 3572], [246, 492, 2380]]),
                (4, [[11880, 77220, 140760], [11880, 83160, 190184]],
                 [[978, 5793, 14594], [978, 6159, 16674]])):
            costs = [[0, 0, 0], [0, 0, 0]]
            offscreen = [[0, 0, 0], [0, 0, 0]]
            for away in STATIONS:
                rows = []
                layouts = list(permutations(set(STATIONS) - {away}, size - 1))
                for places in layouts:
                    home, replacement = places[:2]
                    commands = [["touch", home], ["call", home, "box"], ["touch", replacement],
                                ["touch", away], ["swap", home, replacement]]
                    if size == 4:
                        commands.append(["swap", replacement, places[-1]])
                    rows.append(commands + [["compare", "box", away]])
                for row, actual, places in zip(rows, query(rows), layouts):
                    wanted = list(search_paths(away, places[0], places[1], places[-1]))
                    self.assertEqual(actual, wanted, row)
                    groups = [costs]
                    if all(abs(away - 1 - station) > 4 for station in places):
                        groups.append(offscreen)
                    for i, path in enumerate(actual):
                        strides = sum(abs(a - b) for a, b in zip(path, path[1:]))
                        for group in groups:
                            group[i][0] += 1
                            group[i][1] += len(path) - 1
                            group[i][2] += strides
            self.assertEqual(costs, totals)
            self.assertEqual(offscreen, hidden)

    def test_name_validity_and_capacity(self):
        labels = ["箱" * 16, "a" * 48, *[f"name{i}" for i in range(30)]]
        full = [["touch", 1], *[["call", 1, label] for label in labels]]
        cases = [(full + [["view"]], [view({1: MARK[1]}, dict.fromkeys(labels, MARK[1]))]),
                 (full + [["call", 1, "overflow"]], None), ([["call", 1, "unknown"]], None)]
        for at in (1, 2):
            cases.append(([["touch", 1], ["call", 1, "box"], ["touch", at], ["call", at, "box"]], None))
        for word in ("", "a" * 49, "箱" * 17, "A", "a b", "a\nb", "a\tb", '"', "\\", 1, None, [],
                     "a\u0085b", "\u2028", "a\u2029b", "a\u3000b", "a\u00a0b"):
            cases.append(([["touch", 1], ["call", 1, word]], None))
        self.compare(cases)

    def test_malformed_locations_and_search_history(self):
        cases = [([["swap", 2, 2]], None)]
        for bad in (0, 13, None, 1.2, "1", [], {}):
            for cmd in (["swap", bad, 2], ["swap", 2, bad], ["touch", bad], ["call", bad, "box"]):
                cases.append(([cmd], None))
            for cmd in (["next", bad, 2, []], ["next", 2, bad, []], ["next", 2, 3, [bad]]):
                cases.append(([cmd], [None]))
        for bad in (None, "1", {}, [3] * 13):
            cases.append(([["next", 2, 3, bad]], [None]))
        self.compare(cases)


if __name__ == "__main__":
    unittest.main()
