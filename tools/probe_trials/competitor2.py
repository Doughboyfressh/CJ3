"""Exact finite-horizon selection of a measurement for certain prediction."""

from functools import lru_cache


def choose(rows, targets, remaining):
    """Return an optimal zero-based probe index, or None to stop."""
    n = len(rows)
    if remaining <= 0 or n < 2:
        return None

    # Each bit represents one original hypothesis, including duplicates.
    # Precompute the classes of rows agreeing on each possible observation.
    def classes(values):
        groups = {}
        for i, value in enumerate(values):
            groups[value] = groups.get(value, 0) | (1 << i)
        return tuple(groups.values())

    target_classes = classes(targets)
    if len(target_classes) == 1:
        return None

    # Equivalent partitions induce the same decisions. Keep the first index.
    probes = {}
    for index, column in enumerate(zip(*rows)):
        partition = classes(column)
        if len(partition) > 1:
            probes.setdefault(partition, index)

    @lru_cache(maxsize=None)
    def solve(mask, budget):
        # Scores are (number certain, negative total measurements). Both are
        # additive across branches because each original row has equal weight.
        size = mask.bit_count()
        if any(mask & group == mask for group in target_classes):
            return size, 0, None

        # Stopping on disagreement is an abstention, costing nothing further.
        best = (0, 0)
        action = None
        if budget > 0:
            for partition, index in probes.items():
                parts = [mask & group for group in partition if mask & group]
                if len(parts) < 2:
                    continue  # Also excludes all probes already used on this path.

                # Every row pays for this probe, even on an abstaining path.
                certain, neg_cost = 0, -size
                for part in parts:
                    wins, child_neg_cost, _ = solve(part, budget - 1)
                    certain += wins
                    neg_cost += child_neg_cost
                score = (certain, neg_cost)
                if score > best:
                    best, action = score, index
                    if best == (size, -size):
                        break  # Perfect coverage at minimum possible cost.

        return best[0], best[1], action

    return solve((1 << n) - 1, remaining)[2]
