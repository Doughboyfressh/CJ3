"""Native rota studies and minimum-total schedules on fresh local tables."""
from itertools import permutations
from operator import add, mul
from pathlib import Path
import random
import sys
import tempfile
import unittest

from benchmark_costs import invoke
from benchmark_grids import MEASUREMENTS, device
from profile_checkpoint import ProfileStore

ROOT = Path(__file__).resolve().parents[1]
CHAT = Path(sys.argv.pop(1)).resolve()
LEARN = "Learn grid search from mill"
STUDY = "Study rota shop"
ASK = "Schedule rota shop | wash pack"
BEST = "Scheduled 47 minutes. wash=bram pack=ada."
WORKERS = {"dev": 13, "bram": 9, "cora": 11, "ada": 2}
JOBS = {"wash": 3, "pick": 1, "seal": 5, "pack": 10}


def table(workers=WORKERS, jobs=JOBS, law=mul, omit=()):
    rows = [f"{w} {j} {law(rate, size)}" for w, rate in workers.items()
            for j, size in jobs.items() if (w, j) not in omit]
    return "minutes\n" + "\n".join(rows) + "\n"


def reference(workers, jobs, law, order):
    # Exhaust every injection. The tuple comparison breaks ties by worker
    # name in the user's job order, independently of file and solver order.
    total, chosen = min(
        (sum(law(workers[w], jobs[j]) for w, j in zip(team, order)), team)
        for team in permutations(workers, len(order))
    )
    pairs = " ".join(f"{j}={w}" for j, w in zip(order, chosen))
    return f"Scheduled {total} minutes. {pairs}."


class Rotas(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory(dir=ROOT / "out")
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.tables = self.root / MEASUREMENTS
        self.tables.mkdir(parents=True)
        self.profile = self.root / ".pi-profile"
        self.profile.mkdir()
        (self.profile / "active").write_text("1\n")
        self.lesson = self.tables / "mill.grid"
        self.rota = self.tables / "shop.rota"
        self.rota.write_text(table())

    def chat(self, *turns):
        output, _ = invoke(self.root, CHAT, turns=turns)
        return output.removesuffix("Goodbye. I know 0 facts.\n").strip()

    def learn(self, law=mul):
        grid, _ = device(random.Random(f"independent:{law.__name__}"), set(), law, "dense")
        self.lesson.write_text(grid)
        self.assertIn("Promoted grid search generation 1.", self.chat(LEARN))

    def study(self):
        self.assertIn("Verified rota shop", self.chat(STUDY))

    def refused(self, *turns):
        replies = self.chat(*turns).splitlines()
        self.assertEqual(len(replies), len(turns), replies)
        for reply in replies:
            self.assertTrue(reply.startswith("I cannot"), reply)

    def states(self):
        return {p.name: p.read_bytes() for p in self.profile.glob("*.state")}

    def test_requires_a_verified_study_even_for_fully_measured_jobs(self):
        self.refused(STUDY, ASK)
        self.learn()
        self.assertIn("rota/shop: worker job -> minutes", self.chat("List instruments"))
        reading = self.chat("Read instrument rota/shop | ADA PACK")
        self.assertIn("ada pack -> 20 minutes", reading)
        self.refused(ASK)
        # A single rectangle has only one independent check.
        self.rota.write_text(table({"ada": 2, "bram": 9}, {"wash": 3, "pack": 10}))
        self.refused(STUDY, ASK)
        self.rota.write_text(table())
        self.study()
        frozen = self.states()
        self.assertEqual(self.chat(ASK), BEST)
        self.assertEqual(self.states(), frozen)

    def test_same_name_grid_cannot_replace_a_rota_study(self):
        self.learn()
        # Identical observations in a different instrument do not supply
        # the saved rota study, even if both files share a stem.
        grid = self.tables / "shop.grid"
        grid.write_text("minutes\n" + "".join(f"{x*y} {w} {j}\n"
                                              for w, x in WORKERS.items()
                                              for j, y in JOBS.items()))
        self.assertIn("Verified grid shop", self.chat("Study grid shop"))
        self.refused(ASK)
        self.study()
        self.assertEqual(self.chat(ASK), BEST)
        grid.unlink()
        self.assertEqual(self.chat(ASK), BEST)

    def test_malformed_duplicate_and_traversal_inputs_are_rejected(self):
        self.learn()
        baseline = self.states()
        raw = table()
        (self.tables.parent / "outside.rota").write_text(raw)
        self.refused("Study rota ../outside", "Schedule rota ../outside | wash pack")
        # Leave a valid, independently checkable table around the bad line.
        # A parser silently discarding that line would wrongly pass study.
        bad = ["ada wash 6", "ada wash 7", "eve pack 0", "eve pack -1",
               "eve pack 01", "eve pack 1000001", "eve pack", "eve pack 9 extra",
               "eve ../pack 9", "Eve pack 9", "9 eve pack"]
        for line in bad:
            with self.subTest(line=line):
                self.rota.write_text(raw + line + "\n")
                self.refused(STUDY)
        self.rota.write_text(raw.replace("minutes", "credits"))
        self.refused(STUDY)
        self.assertEqual(self.states(), baseline)

    def test_product_optimum_beats_greedy_and_matches_exhaustive_search(self):
        self.learn()
        self.study()
        # Choosing Ada first would cost 6 + 90 instead of 27 + 20.
        self.assertEqual(self.chat(ASK), BEST)
        orders = [("pack",), ("pack", "wash"), *permutations(JOBS, 3)]
        turns = ["Schedule rota shop | " + " ".join(order) for order in orders]
        self.assertEqual(self.chat(*turns).splitlines(),
                         [reference(WORKERS, JOBS, mul, order) for order in orders])
        self.refused("Schedule rota shop | wash wash", "Schedule rota shop | wash missing",
                     "Schedule rota shop | wash | pack", "Schedule rota shop | ../wash")

    def test_ties_follow_requested_job_order_and_ignore_row_order(self):
        self.learn(add)
        # Every permutation using the two cheapest workers has equal cost.
        for reverse in (False, True):
            rows = table(law=add).splitlines()
            if reverse:
                rows[1:] = reversed(rows[1:])
            self.rota.write_text("\n".join(rows) + "\n")
            self.study()
            self.assertEqual(self.chat(ASK), "Scheduled 24 minutes. wash=ada pack=bram.")
            self.assertEqual(self.chat("Schedule rota shop | pack wash"),
                             "Scheduled 24 minutes. pack=ada wash=bram.")

    def test_six_jobs_are_exact_and_impossible_requests_are_refused(self):
        self.learn()
        workers = {**WORKERS, "eli": 4, "fay": 6, "gus": 8}
        jobs = {**JOBS, "load": 2, "sort": 8, "label": 7}
        self.rota.write_text(table(workers, jobs))
        self.study()
        order = list(jobs)[:6]
        self.assertEqual(self.chat("Schedule rota shop | " + " ".join(order)),
                         reference(workers, jobs, mul, order))
        self.refused("Schedule rota shop | " + " ".join(jobs))
        self.rota.write_text(table(WORKERS, jobs))
        self.study()
        self.refused("Schedule rota shop | " + " ".join(order))

    def test_worker_bound_applies_even_when_every_requested_cost_is_known(self):
        self.learn()
        workers = {f"w{i}": i for i in range(1, 33)}
        jobs = {"wash": 3, "pack": 10}
        self.rota.write_text(table(workers, jobs))
        self.study()
        self.assertEqual(self.chat(ASK), reference(workers, jobs, mul, list(jobs)))
        # Keep two independent checks while crossing the worker limit.
        workers["w33"] = 33
        omit = {(f"w{i}", "pack") for i in range(4, 34)}
        self.rota.write_text(table(workers, jobs, omit=omit))
        self.study()
        self.refused("Schedule rota shop | wash")

    def test_sparse_winning_price_explains_the_observations_after_restart(self):
        self.learn()
        self.rota.write_text(table(omit={("ada", "pack")}))
        self.assertNotIn("ada pack ", self.rota.read_text())
        self.study()
        before = self.states()
        schedule, proof = self.chat(ASK, "Why?").split("\n", 1)
        self.assertEqual(schedule, BEST)
        self.assertIn("wash=bram. Measured 27 minutes.", proof)
        self.assertIn("pack=ada. Estimated 20 minutes.", proof)
        self.assertIn("27 + 20 = 47 minutes.", proof)
        self.assertIn("ada pick, bram pick, bram pack", proof)
        self.assertEqual(self.states(), before)

    def test_uncertified_competitors_cannot_be_silently_excluded(self):
        self.learn()
        # A complete plan is available. Eve has no connection to either job,
        # so the cheapest plan among all workers cannot be certified.
        self.rota.write_text(table() + "eve label 5\n")
        self.study()
        self.refused(ASK)
        # Two checks agree under both sum and product. The unmeasured
        # price for c w would be 50 or 80 depending on the chosen rule.
        self.rota.write_text("minutes\na x 10\na y 10\na z 10\nb x 15\nb y 15\nb z 15\na w 20\nc x 40\n")
        self.study()
        self.refused("Schedule rota shop | w")
        # A connected matrix with two checks still cannot supply a whole
        # number of minutes for c y. The exact product ratio gives 3/2.
        self.rota.write_text("minutes\na x 2\na y 3\na z 5\nb x 4\nb y 6\nb z 10\nc x 1\n")
        self.study()
        self.refused("Schedule rota shop | y")

    def test_current_sources_and_rollback_control_scheduling(self):
        self.learn()
        self.study()
        store = ProfileStore(self.root)
        anchor = store.commit(anchor=True)
        before = self.states()
        for path in (self.rota, self.lesson):
            raw = path.read_bytes()
            if path == self.rota:
                path.write_bytes(raw.replace(b"dev seal 65", b"dev seal 64"))
            else:
                path.unlink()
            self.refused(ASK, STUDY)
            self.assertEqual(self.states(), before)
            path.write_bytes(raw)
            self.assertEqual(self.chat(ASK), BEST)
        self.assertIn("Restored grid search generation 0.", self.chat("Rollback grid search"))
        self.refused(ASK)
        store.restore(anchor)
        self.assertEqual(self.states(), before)
        self.assertEqual(self.chat(ASK), BEST)

    def test_damaged_study_is_not_replaced_during_a_query(self):
        self.learn()
        prior = self.states()
        self.study()
        added = self.states().keys() - prior.keys()
        self.assertEqual(len(added), 1)
        study = self.profile / added.pop()
        raw = study.read_bytes()
        study.write_bytes(raw[:-1])
        self.refused(ASK)
        self.assertEqual(study.read_bytes(), raw[:-1])
        study.write_bytes(raw)
        self.assertEqual(self.chat(ASK), BEST)


if __name__ == "__main__":
    unittest.main()
