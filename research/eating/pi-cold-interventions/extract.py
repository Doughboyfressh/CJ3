"""Weights-only candidate generation for two explicitly supported donor graphs."""
import numpy as np


def factors(graph, left, right, output):
    """Expand the graph symbolically into separable terms. Drop shared logit offsets."""
    output = output - output.mean(axis=0)
    if graph == "product":
        return left, right, output
    if graph == "square":
        ones = np.ones_like(left)
        return (np.hstack((left**2, 2*left, ones)),
                np.hstack((ones, right, right**2)),
                np.hstack((output, output, output)))
    raise ValueError(f"unsupported graph: {graph}")


def gram_shift(matrix, shift):
    return matrix.T @ np.roll(matrix, -shift, axis=0)


def extract(graph, left, right, output):
    """Input metadata supplies the residue order. No examples, labels, activations or forward function."""
    if left.shape != right.shape or left.shape != output.shape or left.ndim != 2:
        raise ValueError("expected three equal token-by-feature matrices")
    a, b, c = factors(graph, left, right, output)
    p = len(c)
    # Inner product between a score tensor and its translated copy, computed
    # entirely by contracting parameter matrices. A cyclic shift preserves norm,
    # so maximizing the inner product minimizes squared translation error.
    change_a = gram_shift(a, 1) * gram_shift(b, 0)
    change_b = gram_shift(a, 0) * gram_shift(b, 1)
    class_shifts = [gram_shift(c, s) for s in range(p)]
    u = int(np.argmax([np.sum(change_a * g) for g in class_shifts]))
    v = int(np.argmax([np.sum(change_b * g) for g in class_shifts]))
    # Marginalize one symbolic axis at a time. This never creates the table
    # of donor predictions or selects an answer for an individual input pair.
    ids = np.arange(p)
    by_offset = np.stack([np.sum(b*c[(v*ids+s) % p], axis=0) for s in ids])
    d = int(np.argmax([np.sum(a*by_offset[(u*ids+s) % p]) for s in ids]))
    return u, v, d, p


def pi_source(rule):
    u, v, d, p = rule
    return f"skill eaten(a, b) -> Any {{ return ({u} * a + {v} * b + {d}) % {p} }}\n"
