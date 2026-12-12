def choose(rows, targets, remaining):
    """Return the first probe of an optimal policy, or None to stop."""
    if not rows or remaining <= 0:
        return None

    probes = range(len(rows[0]))
    memo = {}

    def solve(indices, budget):
        # Score = (hypotheses resolved with certainty, negative total probes).
        # Keep row identities so duplicate hypotheses retain their weight.
        key = (indices, budget)
        if key in memo:
            return memo[key]

        count = len(indices)
        target = targets[indices[0]]
        if all(targets[i] == target for i in indices):
            result = ((count, 0), None)
        elif budget == 0:
            result = ((0, 0), None)
        else:
            best = (0, 0)  # Abstain immediately.
            choice = None
            for probe in probes:
                groups = {}
                for i in indices:
                    groups.setdefault(rows[i][probe], []).append(i)
                if len(groups) == 1:
                    continue

                # Each hypothesis pays once for this probe. Observation
                # branches can then be optimized independently and summed.
                resolved, neg_cost = 0, -count
                for group in groups.values():
                    score, _ = solve(tuple(group), budget - 1)
                    resolved += score[0]
                    neg_cost += score[1]
                score = (resolved, neg_cost)
                if score > best:
                    best, choice = score, probe
                    if best == (count, -count):
                        break
            result = (best, choice)

        memo[key] = result
        return result

    return solve(tuple(range(len(rows))), remaining)[1]
