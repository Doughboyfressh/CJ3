"""Seeded, finite-world benchmark for adaptive measurement.

Each emitted record is a complete decision problem. The listed hypotheses
are equiprobable. A probe reveals the entry in its column for the actual
hypothesis. A prediction is certain exactly when every remaining hypothesis
has the same target. Maximize the number of hypotheses resolved with
certainty, then minimize the sum of depths over ALL hypotheses, including
those left unresolved. The budget bounds depth on each branch.

The generators first enumerate physical or procedural scenarios. Sampling
controls only panel size, hypothesis count, and observational ambiguity.
There is no reference to a learner or its choices in this module.
"""

from collections import defaultdict
from functools import lru_cache
from itertools import combinations, permutations
from random import Random


def _tram():
    """Journey times on a ring with five cross-town express connections."""
    stops = range(10)
    links = [(i, (i + 1) % 10, 4) for i in stops]
    links += [(i, i + 5, 6) for i in range(5)]
    trips = list(combinations(stops, 2))
    # Trip 0 -> 4 is reserved for the forecast.
    trips.remove((0, 4))

    def times(delays, maintenance):
        d = [[0 if i == j else 1000 for j in stops] for i in stops]
        for link, (i, j, minutes) in enumerate(links):
            if maintenance and (i, j) == (0, 5):
                continue
            d[i][j] = d[j][i] = minutes + (7 if link in delays else 0)
        for k in stops:
            for i in stops:
                for j in stops:
                    d[i][j] = min(d[i][j], d[i][k] + d[k][j])
        return d

    # Three segments are slow. Passenger signs round up to five minutes.
    # Predict the exact best travel time after an express link closes.
    for delays in combinations(range(len(links)), 3):
        current = times(delays, False)
        signs = tuple(5 * ((current[i][j] + 4) // 5) for i, j in trips)
        yield signs, times(delays, True)[0][4]


def _freight():
    """Load sensors on a square deck with nine cargo positions."""
    cells = range(9)
    zones = [tuple(range(i, i + 3)) for i in (0, 3, 6)]
    zones += [tuple(range(i, 9, 3)) for i in range(3)]
    zones += [(i, i + 1, i + 3, i + 4) for i in (0, 1, 3, 4)]
    zones += [(0, 4, 8), (2, 4, 6)]

    # Two double loads and three single loads. Each sensor weighs a zone.
    # The lifting moment about the west hinge uses arm lengths 1, 2, 3.
    for heavy in combinations(cells, 2):
        for light in combinations([i for i in cells if i not in heavy], 3):
            mass = [2 if i in heavy else int(i in light) for i in cells]
            readings = tuple(sum(mass[i] for i in zone) for zone in zones)
            moment = sum(mass[i] * (1 + i % 3) for i in cells)
            yield readings, moment


def _solar():
    """Behind-the-meter storage with separate charge and discharge limits."""
    # Net hourly generation in kWh. Negative values require battery or grid
    # power. Every experiment starts from the same unknown initial charge.
    trials = (
        (-4, -3), (2, -3, -4), (4, 3, -5), (-1, 5, -2, -4),
        (1, 2, -3, -3), (-3, 1, -2), (5, -4, 5, -4), (-6, 3, -6),
        (-2, -2, 4, -4), (3, 3, 3, -3, -4), (-2, 4, -1, 3, -5),
        (1, 1, 1, -4, -3), (-5, -1, 5, -2), (-1, -1, -2, -2),
        (-4, 4, -3, 3, -1), (5, 1, -2, -2, -2), (2, 2, -6),
        (-3, -3, 3, 3, -5), (4, -2, 1, -3), (-3, 2, 2, -3),
    )
    forecast = (-2, 1, 5, 2, -4, -5, -2)
    cents = (18, 18, 12, 12, 34, 34, 18)

    def imports(profile, capacity, intake, output, initial):
        charge = initial
        for net in profile:
            if net >= 0:
                charge = min(capacity, charge + min(intake, net))
                yield 0
            else:
                drawn = min(charge, output, -net)
                charge -= drawn
                yield -net - drawn

    # Trial meters report grid purchases rounded up to two kWh.
    # The forecast bill uses exact hourly imports at time-of-use prices.
    for capacity in range(4, 11):
        for intake in range(1, 5):
            for output in range(1, 5):
                for initial in range(capacity + 1):
                    setup = capacity, intake, output, initial
                    readings = tuple(2 * ((sum(imports(t, *setup)) + 1) // 2)
                                     for t in trials)
                    bill = sum(p * q for p, q in zip(cents, imports(forecast, *setup)))
                    yield readings, bill


def _workshops():
    """Six attendees pick workshops in a fixed but unknown priority order."""
    choices = (
        (0, 1, 2, 3), (0, 2, 1, 3), (1, 2, 0, 3),
        (1, 3, 0, 2), (2, 0, 1, 3), (3, 1, 2, 0),
    )
    trials = ((2, 2, 1, 1), (1, 2, 2, 1), (2, 1, 1, 2),
              (1, 1, 2, 2), (1, 2, 1, 2))
    proposed = (2, 1, 2, 1)

    def ranks(order, seats):
        available = list(seats)
        result = [0] * len(order)
        for person in order:
            for rank, workshop in enumerate(choices[person], 1):
                if available[workshop]:
                    available[workshop] -= 1
                    result[person] = rank
                    break
        return result

    # A probe reports one attendee's assigned preference rank in a trial.
    # Forecast the total number of higher preferences denied in a new plan.
    for order in permutations(range(len(choices))):
        reports = tuple(rank for seats in trials for rank in ranks(order, seats))
        yield reports, sum(rank - 1 for rank in ranks(order, proposed))


@lru_cache(maxsize=None)
def _universe(generate):
    """Deterministic cache of complete records, omitting invariant probes."""
    records = list(generate())
    columns = [j for j, values in enumerate(zip(*(r for r, _ in records)))
               if len(set(values)) > 1]
    return records, columns


def _sample(rng, generate, size, width, pairs):
    """Choose distinct signatures, pairing some with conflicting forecasts.

    A signature is the full vector of readings for the chosen probes. We
    sample signatures uniformly, then sample compatible forecast values.
    The prior for the resulting case is uniform over its individual rows.
    """
    records, columns = _universe(generate)
    for _ in range(1000):
        panel = rng.sample(columns, width)
        groups = defaultdict(set)
        for readings, target in records:
            groups[tuple(readings[j] for j in panel)].add(target)

        ambiguous = [row for row in groups if len(groups[row]) >= 2]
        if len(ambiguous) < pairs or len(groups) < size - pairs:
            continue
        doubles = rng.sample(ambiguous, pairs)
        singles = rng.sample([r for r in groups if r not in doubles], size - 2 * pairs)
        sample = [(r, t) for r in doubles for t in rng.sample(sorted(groups[r]), 2)]
        sample += [(r, rng.choice(sorted(groups[r]))) for r in singles]
        rng.shuffle(sample)
        rows, targets = zip(*sample)

        # Skip constant targets, inert or repeated readings, and exact copies
        # of the requested forecast in the measurement panel.
        observed = list(zip(*rows))
        if len(set(targets)) < 2 or targets in observed:
            continue
        if len(set(observed)) < width or any(len(set(c)) < 2 for c in observed):
            continue
        return [list(r) for r in rows], list(targets)
    raise RuntimeError("Unable to form a panel with the requested dimensions")


def cases(seed):
    """Yield 24 fresh cases per family for an integer seed, in shuffled order."""
    rng = Random(seed)
    batch = []
    for family, generate in (("tram", _tram), ("freight", _freight),
                             ("solar", _solar), ("workshops", _workshops)):
        for budget in (1, 2, 3):
            widths = list(range(4, 9)) + rng.sample(range(4, 9), 3)
            rng.shuffle(widths)
            mixed = rng.sample(range(5, 13), 3)
            for size, width in enumerate(widths, start=5):
                pairs = 0
                if size in mixed:
                    pairs = rng.randint(1, 2) if size >= 8 else 1
                # One fully ambiguous control per family. Every possible
                # reading vector is shared by two incompatible forecasts.
                if budget == 2 and size == 10:
                    width, pairs = 4, 5
                rows, targets = _sample(rng, generate, size, width, pairs)
                batch.append(dict(family=family, rows=rows, targets=targets,
                                  budget=budget))
    rng.shuffle(batch)
    yield from batch
