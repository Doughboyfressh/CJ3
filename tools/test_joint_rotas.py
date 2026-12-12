"""Exercise native joint job ordering and assignment on private setup tables."""
from itertools import combinations, permutations, product
from operator import mul
from pathlib import Path
import random
import sys
import tempfile
import unittest

from benchmark_costs import invoke
from benchmark_grids import MEASUREMENTS, device

ROOT = Path(__file__).resolve().parents[1]
CHAT = Path(sys.argv.pop(1)).resolve()
WORKERS = {"dev": 13, "bram": 9, "cora": 11, "ada": 2}
JOBS = {"wash": 3, "pick": 1, "seal": 5, "pack": 10}
ASK = "Schedule rota shop | wash pack | setup warm"
BEST = "Scheduled 105 minutes. pack=ada wash=dev."


def meter(base, edges):
    # Supply all direct probes and two fresh checks. The best four-job
    # route is never present, even as a validation row.
    paths = [(job,) for job in base] + list(product(base, repeat=2))
    paths += [("pick", "pick", "seal"), ("seal", "pack", "pack")]
    lines = ["minutes " + " ".join(base)]
    for path in paths:
        total = base[path[0]] + sum(edges[pair] for pair in zip(path, path[1:]))
        lines.append(f"{total} {' '.join(path)}")
    return "\n".join(lines) + "\n"


def running_meter(base):
    # Each step charges the sum of all isolated prices up to that
    # point. Hold out every order of three different jobs.
    jobs = ("wash", "pick", "pack")
    lines = ["minutes " + " ".join(jobs)]
    for n in range(1, 4):
        for path in product(jobs, repeat=n):
            if len(set(path)) == 3 or sum(base[j] for j in path) > 1_000_000:
                continue
            cost = sum((n-i)*base[j] for i, j in enumerate(path))
            lines.append(f"{cost} {' '.join(path)}")
    return "\n".join(lines) + "\n"


def reference(jobs, base, edges):
    # Independent enumeration over both dimensions. Use the initial
    # charge and the individual transitions directly, never prefix totals.
    def cost(order, team):
        duration = sum(WORKERS[w] * JOBS[j] for w, j in zip(team, order))
        setup = base[team[0]][order[0]]
        setup += sum(edges[w][a, b] for w, a, b in zip(team[1:], order, order[1:]))
        return duration + setup

    total, order, team = min((cost(order, team), order, team)
                             for order in permutations(jobs)
                             for team in permutations(WORKERS, len(jobs)))
    pairs = " ".join(f"{j}={w}" for j, w in zip(order, team))
    return f"Scheduled {total} minutes. {pairs}."


class JointRotas(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory(dir=ROOT / "out")
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.profile = self.root / ".pi-profile"
        self.profile.mkdir()
        (self.profile / "active").write_text("1\n")
        self.benches = self.root / "examples/native/benches"
        self.benches.mkdir(parents=True)
        tables = self.root / MEASUREMENTS
        tables.mkdir(parents=True)
        lesson, _ = device(random.Random("independent setup lesson"), set(), mul, "dense")
        (tables / "mill.grid").write_text(lesson)
        self.rota = tables / "shop.rota"
        # One winning duration has to be inferred rather than looked up.
        self.rota.write_text("minutes\n" + "".join(
            f"{w} {j} {x*y}\n" for w, x in WORKERS.items() for j, y in JOBS.items()
            if (w, j) != ("ada", "pack")))
        rng = random.Random(2459)
        self.base = {w: {j: rng.randint(0, 80) for j in JOBS} for w in WORKERS}
        self.edges = {w: {pair: rng.randint(0, 80) for pair in product(JOBS, repeat=2)}
                      for w in WORKERS}
        for w in WORKERS:
            self.path(w).write_text(meter(self.base[w], self.edges[w]))
        self.assertIn("Verified rota shop", self.chat("Learn grid search from mill", "Study rota shop"))

    def path(self, worker):
        return self.benches / f"warm-{worker}.jobs"

    def chat(self, *turns):
        output, _ = invoke(self.root, CHAT, turns=turns)
        return output.removesuffix("Goodbye. I know 0 facts.\n").strip()

    def study(self, workers=WORKERS):
        # Twenty training readings and two challenges require two rounds.
        result = self.chat(*(f"Study transitions for warm-{w}" for w in workers for _ in range(2)))
        self.assertEqual(result.count("Verified the transition program"), len(workers), result)

    def states(self):
        return {p.name: p.read_bytes() for p in self.profile.glob("*.state")}

    def refuse(self, *turns):
        before = self.states()
        answers = self.chat(*turns).splitlines()
        self.assertEqual(len(answers), len(turns), answers)
        for answer in answers:
            self.assertTrue(answer.startswith("I cannot"), answer)
        self.assertEqual(self.states(), before)

    def test_every_subset_matches_exhaustive_search_after_restart(self):
        self.study()
        before = self.states()
        groups = [g for n in range(1, 5) for g in combinations(JOBS, n)]
        turns = ["Schedule rota shop | " + " ".join(reversed(g)) + " | setup warm" for g in groups]
        self.assertEqual(self.chat(*turns).splitlines(),
                         [reference(g, self.base, self.edges) for g in groups])
        self.assertEqual(self.states(), before)

    def test_setup_changes_both_order_and_assignment_and_explains_increments(self):
        self.study()
        ordinary, joint, why = self.chat("Schedule rota shop | wash pack", ASK, "Why?").split("\n", 2)
        self.assertEqual(ordinary, "Scheduled 47 minutes. wash=bram pack=ada.")
        self.assertEqual(joint, BEST)
        self.assertIn("I compared 2 job orders", why)
        self.assertIn("pack=ada. Estimated 20 minutes.", why)
        self.assertIn("warm-ada.jobs for pack costs 41 - 0 = 41", why)
        self.assertIn("warm-dev.jobs for pack wash costs 51 - 46 = 5", why)
        self.assertIn("20 + 41 + 39 + 5 = 105 minutes.", why)

    def test_setup_can_depend_on_more_than_the_previous_job(self):
        for worker in WORKERS:
            self.path(worker).write_text(running_meter(self.base[worker]))
        response = self.chat(*(f"Study costs for warm-{w}" for w in WORKERS))
        self.assertEqual(response.count("Verified the cost program"), len(WORKERS), response)
        answer, proof = self.chat(ASK.replace("wash pack", "wash pick pack"), "Why?").split("\n", 1)
        self.assertEqual(answer, "Scheduled 243 minutes. pick=dev wash=bram pack=ada.")
        # Ada's last setup includes all three of her prices, 73 + 4 + 41.
        self.assertIn("warm-ada.jobs for pick wash pack costs 268 - 150 = 118", proof)
        self.assertIn("13 + 23 + 27 + 42 + 20 + 118 = 243 minutes.", proof)

    def test_verified_meter_still_must_cover_every_candidate(self):
        # Cora is uncompetitive, but the final marginal charge on any
        # three distinct jobs exceeds her program's arithmetic bound.
        self.path("cora").write_text(running_meter({"wash": 440000, "pick": 340000, "pack": 300000}))
        self.assertIn("Verified the cost program", self.chat("Study costs for warm-cora"))
        self.study(["ada", "bram", "dev"])
        self.assertEqual(self.chat(ASK), BEST)
        self.refuse(ASK.replace("wash pack", "wash pick pack"))

    def test_zero_setup_and_ties_follow_job_then_worker_names(self):
        self.rota.write_text("minutes\n" + "".join(
            f"{w} {j} {size}\n" for w in WORKERS for j, size in JOBS.items()))
        self.assertIn("Verified rota shop", self.chat("Study rota shop"))
        for w in WORKERS:
            self.path(w).write_text(meter(dict.fromkeys(JOBS, 0),
                                          dict.fromkeys(product(JOBS, repeat=2), 0)))
        self.study()
        expected = "Scheduled 13 minutes. pack=ada wash=bram."
        self.assertEqual(self.chat(ASK, ASK.replace("wash pack", "pack wash")).splitlines(),
                         [expected, expected])

    def test_no_automatic_studies_or_dropping_unverified_competitors(self):
        self.refuse(ASK)
        self.study(["ada", "dev", "bram"])
        self.refuse(ASK)
        self.assertIn("More readings needed.", self.chat("Study transitions for warm-cora"))
        self.refuse(ASK)
        self.assertIn("Verified the transition program", self.chat("Study transitions for warm-cora"))
        self.assertEqual(self.chat(ASK), BEST)
        state = self.profile / "cost_warm-cora.state"
        saved = state.read_bytes()
        for other in (saved[:-1], (self.profile / "cost_warm-dev.state").read_bytes()):
            state.write_bytes(other)
            self.refuse(ASK)
        state.write_bytes(saved)
        self.assertEqual(self.chat(ASK), BEST)

    def test_invalid_or_changed_unselected_meter_invalidates_the_comparison(self):
        self.study()
        path = self.path("cora")
        raw = path.read_text()
        path.unlink()
        self.refuse(ASK)
        for bad in (raw.replace("minutes", "seconds"), raw.replace("wash", "label"),
                    raw + "9 wash\n", raw.replace("48 wash\n", "47 wash\n")):
            path.write_text(bad)
            self.refuse(ASK)
        path.write_text(raw)
        self.assertEqual(self.chat(ASK), BEST)

    def test_parser_and_joint_bounds(self):
        self.refuse(*(ASK.replace("setup warm", suffix) for suffix in (
            "", "setup", "warm", "setup ../warm", "setup warm extra", "setup " + "a"*48,
            "setup warm | setup warm")), ASK.replace("wash pack", "wash wash"),
            ASK.replace("wash pack", "wash bad"))
        rows = self.rota.read_text()
        self.rota.write_text(rows + "eli bake 9\n")
        self.assertIn("four jobs", self.chat(ASK.replace("wash pack", "wash pack pick seal bake")))
        self.rota.write_text(rows + "".join(f"extra{i} wash 9\n" for i in range(5)))
        self.assertIn("eight workers", self.chat(ASK))


if __name__ == "__main__":
    unittest.main()
