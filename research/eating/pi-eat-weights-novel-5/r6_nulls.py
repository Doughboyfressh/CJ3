"""Round 6 nulls (mandatory) — adapted to this donor.

The "proposal" under test is fixed (round 5's p2 = ((s+c)%113)); the
null asks whether the intervention procedure yields high fidelity on a
donor where no true s exists in layer 1. Three null donors, same grid
as the main experiment (canonical targets x all forced v):

  random:      fresh random TwoLayer(d=128, seed=123).
  upstream:    donor_s2 with layer-1 WEIGHT matrices shuffled (tok, pos,
               attn1 in/out proj, mlp1 linears) — destroys the s
               representation in H1 while layer 2 stays intact.
  out_shuffle: donor_s2 with the out head's rows permuted (seed 123) —
               output labels are permuted, so p2 predictions should match
               only at chance.

A null "succeeds" only if fidelity (a)/(b)/(c) on nonself patches is
high (>> chance 1/113). If any null succeeds, the bar is wrong — fix it,
re-run, and preserve the degenerate hit in the JSONs (round 5 precedent).
Output distributions (distinct patched values) are recorded to catch
collapse to a constant.
"""
import copy
import json
import time

import numpy as np
import torch

import r6_common as R
from r6_intervene import score_grid


def log(msg):
    print(msg, flush=True)


def upstream_shuffle(two, seed=123):
    m = copy.deepcopy(two)
    torch.manual_seed(seed)
    with torch.no_grad():
        for name in ("tok.weight", "pos.weight",
                     "attn1.in_proj_weight", "attn1.out_proj.weight",
                     "mlp1.0.weight", "mlp1.2.weight"):
            p = dict(m.named_parameters())[name]
            flat = p.view(-1).clone()
            flat = flat[torch.randperm(flat.numel())]
            p.copy_(flat.view(p.shape))
    m.eval()
    return m


def out_shuffle(two, seed=123):
    m = copy.deepcopy(two)
    torch.manual_seed(seed)
    perm = torch.randperm(R.P)
    with torch.no_grad():
        m.out.weight.copy_(m.out.weight[perm])
        m.out.bias.copy_(m.out.bias[perm])
    m.eval()
    return m


def run_null(name, model):
    t0 = time.time()
    a, b, c, s = R.canonical_targets()
    at = torch.tensor(a)
    bt = torch.tensor(b)
    ct = torch.tensor(c)
    H1 = R.H1_for(model, at, bt, ct)
    unpatched = R.out_for(model, at, bt, ct)
    truth = ((a + b) % R.P + c) % R.P
    src = R.source_rows(model, variant=0)
    patched = R.patched_outputs(model, H1, src)
    res = score_grid(patched, unpatched, s, c)
    vals, cnts = np.unique(patched, return_counts=True)
    res["patched_output_distribution"] = {
        "n_distinct": int(len(vals)),
        "mode_value": int(vals[int(np.argmax(cnts))]),
        "mode_count": int(cnts.max()),
        "total": int(patched.size),
    }
    res["unpatched_acc_vs_truth"] = float(np.mean(unpatched == truth))
    res["wall_s"] = time.time() - t0
    log(f"[null:{name}] " + json.dumps({
        "a_nonself": res["a_fidelity_at_destination"]["nonself"],
        "b_nonself": res["b_fidelity_of_change"]["nonself"],
        "c_nonself": res["c_task_correctness"]["nonself"],
        "d_nonself": res["d_miswired_injection"]["nonself"],
        "distinct_patched": res["patched_output_distribution"]["n_distinct"],
        "unpatched_acc": res["unpatched_acc_vs_truth"],
    }))
    return res


def main():
    t0 = time.time()
    out = {}
    rand = R.C.random_two(d=128, seed=123)
    out["random"] = run_null("random", rand)
    two, _ = R.load_s2()
    out["upstream_shuffle"] = run_null("upstream_shuffle",
                                       upstream_shuffle(two, seed=123))
    out["out_row_shuffle"] = run_null("out_row_shuffle",
                                      out_shuffle(two, seed=123))
    out["wall_s"] = time.time() - t0
    with open("r6_nulls.json", "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    log(f"[nulls] done in {time.time() - t0:.1f}s")
    return out


if __name__ == "__main__":
    main()
