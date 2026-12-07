"""Recover a cyclic coordinate at an unlabeled categorical handoff."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from experiment import hidden, train
from extract import extract, gram_shift


def recover_order(first):
    a, b, out = first
    c = out - out.mean(axis=0)
    # For candidate hidden labels i,j estimate the alignment between class i
    # and class j after moving the first input by one, marginalized over both
    # symbolic inputs. A shared label permutation conjugates this matrix.
    affinity = c @ (gram_shift(a, 1) * gram_shift(b, 0)) @ c.T
    rows, cols = linear_sum_assignment(-affinity)
    step = dict(zip(rows, cols))
    order = [0]
    while step[order[-1]] != 0:
        order.append(step[order[-1]])
    return order if len(order)==len(c) else None


def propose(first, second):
    order = recover_order(first)
    if order is None:
        return None
    # Choose a coordinate convention and apply it consistently on both
    # sides. Internal coefficients depend on this choice, the composite does not.
    stage1 = extract("product", first[0], first[1], first[2,order])
    stage2 = extract("product", second[0,order], second[1], second[2])
    u,v,d,p = stage1
    k,l,e,_ = stage2
    return (k*u % p, k*v % p, l, (k*d+e) % p, p)


def run_donor(weights, a, b):
    left,right,out = weights
    return (hidden("product", left[a], right[b]) @ out.T).argmax(axis=-1)


def evaluate(first, second, proposal, truth):
    p = first.shape[1]
    a,b,c = np.indices((p,p,p))
    donor = run_donor(second, run_donor(first,a,b), c)
    report = {"pairs_of_stages": 1, "triples": int(donor.size),
              "donor_correct": int((donor==truth).sum()), "proposal":proposal}
    if proposal is None:
        report["accepted"] = False
        return report
    u,v,w,d,p = proposal
    predicted=(u*a + v*b + w*c + d) % p
    return dict(report, matches_donor=int((predicted==donor).sum()),
                matches_law=int((predicted==truth).sum()), accepted=bool((predicted==donor).all()))


def main():
    p = 11
    first_law = (2,8,4)
    second_law = (7,2,5)
    first,_,_ = train("product",p,first_law,2)
    second,_,_ = train("product",p,second_law,3)
    a,b,c = np.indices((p,p,p))
    truth = (7*((2*a+8*b+4)%p)+2*c+5)%p
    records = []
    for seed in range(20):
        rng = np.random.default_rng(200+seed)
        perm = rng.permutation(p)
        up,down = first.copy(),second.copy()
        up[2] = first[2,perm]
        down[0] = second[0,perm]
        for name, tail in [("matched relabel",down), ("one-sided relabel",second)]:
            proposal = propose(up,tail)
            records.append(dict(seed=seed,case=name,**evaluate(up,tail,proposal,truth)))
    folder=Path(__file__).resolve().parent
    (folder/"composition-results.json").write_text(json.dumps(records,indent=2)+"\n")
    for case in ["matched relabel", "one-sided relabel"]:
        group=[r for r in records if r["case"]==case]
        print(case, sum(r["accepted"] for r in group), "/", len(group), group[0])
    good=records[0]
    if good["accepted"]:
        u,v,w,d,p = good["proposal"]
        (folder/"composed.pi").write_text(
            f"skill composed(a, b, c) -> Any {{ return ({u} * a + {v} * b + {w} * c + {d}) % {p} }}\n")


if __name__=="__main__":
    main()
