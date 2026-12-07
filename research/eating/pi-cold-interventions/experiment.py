"""Run with OPENBLAS_NUM_THREADS=1 python experiment.py. Requires NumPy and SciPy."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from extract import extract, pi_source


def hidden(graph, left, right):
    if graph == "product":
        return left * right
    return (left + right)**2


def train(graph, p, law, seed, degree=1):
    width = 48
    rng = np.random.default_rng(seed)
    i, j = np.indices((p, p))
    target = (law[0]*i**degree + law[1]*j + law[2]) % p
    mask = rng.random((p, p)) < .75
    a, b = np.where(mask)
    labels = target[mask]
    rows = np.arange(len(labels))
    penalty = .0001

    def objective(theta):
        left, right, out = theta.reshape(3, p, width)
        x, y = left[a], right[b]
        h = hidden(graph, x, y)
        logits = h @ out.T
        loss = np.mean(logsumexp(logits, axis=1) - logits[rows, labels])
        delta = softmax(logits, axis=1)
        delta[rows, labels] -= 1
        delta /= len(rows)
        dh = delta @ out
        dl, dr = np.zeros_like(left), np.zeros_like(right)
        dx, dy = (y, x) if graph == "product" else (2*(x+y), 2*(x+y))
        np.add.at(dl, a, dh*dx)
        np.add.at(dr, b, dh*dy)
        grad = np.stack([dl, dr, delta.T @ h]).ravel()
        return loss + .5*penalty*(theta@theta), grad + penalty*theta

    initial = rng.normal(0, .15, 3*p*width)
    result = minimize(objective, initial, jac=True, method="L-BFGS-B",
                      options={"maxiter": 450, "ftol": 1e-12})
    return result.x.reshape(3, p, width), target, mask


def audit(graph, weights, rule, target=None, mask=None):
    left, right, out = weights
    u, v, d, p = rule
    i, j = np.indices((p, p))
    prediction = (u*i + v*j + d) % p
    scores = hidden(graph, left[:, None], right[None, :]) @ out.T
    winners = scores.argmax(axis=2)
    selected = np.take_along_axis(scores, prediction[:, :, None], axis=2)[:, :, 0]
    scores[i,j,prediction] = -np.inf
    margin = selected - scores.max(axis=2)
    record = dict(rule=list(rule), pairs=p*p, agreements=int((prediction==winners).sum()),
                  min_margin=float(margin.min()), accepted=bool((margin > 1e-8).all()))
    if target is not None:
        record.update(heldout=int((~mask).sum()),
                      heldout_donor_correct=int((winners[~mask]==target[~mask]).sum()))
    return record


def main():
    folder = Path(__file__).resolve().parent
    runs = []
    # Pilot seeds 2..4 used during development. Additional seeds 5..9.
    for graph in ["product", "square"]:
        for seed in range(2,10):
            law = [(2, 8, 4), (7, 2, 5), (3, 4, 6)][(seed-2) % 3]
            weights, target, mask = train(graph, 11, law, seed)
            candidate = extract(graph, *weights)
            record = audit(graph, weights, candidate, target, mask)
            runs.append(dict(graph=graph, seed=seed, law=law, **record))
            if graph=="product" and seed==2 and record["accepted"]:
                np.savez(folder/"example-checkpoint.npz", left=weights[0],
                         right=weights[1], output=weights[2])
                (folder/"eaten.pi").write_text(pi_source(candidate))
            # A class permutation breaks the ordered-output hypothesis.
            shuffled = weights.copy()
            shuffled[2] = weights[2, np.random.default_rng(100+seed).permutation(11)]
            runs.append(dict(graph=graph, seed=seed, control="output rows shuffled",
                             **audit(graph, shuffled, extract(graph, *shuffled))))
    (folder/"results.json").write_text(json.dumps(runs, indent=2)+"\n")
    for graph in ["product", "square"]:
        group = [r for r in runs if r["graph"]==graph and "control" not in r]
        print(graph, "rule recovered", sum(r["rule"][:3]==list(r["law"]) for r in group),
              "exact donor agreement", sum(r["accepted"] for r in group), "/", len(group))
    print("controls accepted", sum(r["accepted"] for r in runs if "control" in r))


if __name__ == "__main__":
    main()
