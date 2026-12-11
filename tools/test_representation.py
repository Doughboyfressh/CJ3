"""External evaluation of Pi's bounded representation search. No final labels
are sent to the learner. Each prediction call starts a fresh native process.
"""
import json
from pathlib import Path
import random
import subprocess
import sys
import unittest

BINARY = Path(sys.argv.pop(1) if len(sys.argv) > 1 else "out/representation").resolve()


def call(**request):
    result = subprocess.run([BINARY], input=json.dumps(request) + "\n",
                            text=True, capture_output=True, check=True, timeout=10)
    return json.loads(result.stdout)


def rows(xs, rules=((1, 0), (2, 1))):
    return [[x, [x % 2, group], a*x+b]
            for x in xs for group, (a, b) in enumerate(rules)]


class Representation(unittest.TestCase):
    def fit(self, train=None, validation=None, width=2):
        return call(action="fit", train=rows(range(1, 5)) if train is None else train,
                    validation=rows(range(5, 9)) if validation is None else validation,
                    width=width)

    def predict(self, model, samples):
        return call(action="predict", model=model, rows=[r[:2] for r in samples])

    def test_context_transfer_and_restart(self):
        model = self.fit()
        self.assertEqual(model, [1, [[1, 0], [2, 1]]])
        # Far outside training and validation; same units/feature contract in
        # a different application (resource counts vs production counts).
        final = rows([13, 21, 37, 55, 89])
        self.assertEqual(self.predict(json.loads(json.dumps(model)), final),
                         [r[2] for r in final])

    def test_ablation(self):
        self.assertIsNone(self.fit(width=1))
        model = self.fit()
        final = rows([13, 21, 37])
        stripped = [[r[0], [r[1][0], 0], r[2]] for r in final]
        self.assertLess(sum(a == r[2] for a, r in zip(self.predict(model, stripped), final)),
                        len(final))

    def test_shuffled_feature_rejected(self):
        rng = random.Random(731)
        train, validation = rows(range(1, 9)), rows(range(9, 17))
        for samples in (train, validation):
            flags = [r[1][1] for r in samples]
            rng.shuffle(flags)
            for row, flag in zip(samples, flags):
                row[1][1] = flag
        self.assertIsNone(self.fit(train, validation))

    def test_redundant_feature_retired(self):
        same = ((2, 3), (2, 3))
        model = self.fit(rows(range(1, 5), same), rows(range(5, 9), same))
        self.assertEqual(model, [-1, [[2, 3]]])

    def test_validation_cannot_fit_or_leak(self):
        validation = rows(range(5, 9))
        validation[-1][2] += 1
        self.assertIsNone(self.fit(validation=validation))
        self.assertIsNone(self.fit(validation=[]))
        self.assertIsNone(self.fit(validation=[r for r in rows(range(5, 9)) if r[1][1] == 0]))

    def test_unknown_feature_abstains(self):
        model = self.fit()
        self.assertEqual(call(action="predict", model=model,
                              rows=[[10, []], [10, [0, 2]]]), [None, None])

    def test_different_rules(self):
        for rules in (((-2, 3), (3, -4)), ((0, 7), (4, 8)), ((1, -8), (-4, 1))):
            model = self.fit(rows(range(1, 5), rules), rows(range(5, 9), rules))
            final = rows([-23, -11, 19, 43], rules)
            self.assertEqual(self.predict(model, final), [r[2] for r in final])


if __name__ == "__main__":
    unittest.main(verbosity=2)
