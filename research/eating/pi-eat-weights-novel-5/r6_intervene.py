"""Round 6 step 3 — the four comparisons on the patched donor.

Grid: canonical targets (a=s, b=0, c) for all (s, c) in 0..112 x 0..112
(12,769 targets); for each, patch the '=' row of H1 with the borrowed
row for every forced value v in 0..112. That covers all 12,769 forced
endpoints (v, c) against all 113 original s values: 1,442,897 patches.

Comparisons (INTERVENTIONS.md §Endpoints):
  (a) fidelity at destination: patched(v) == donor's own unpatched
      output on an ordinary input with s=v, same c  [D(v, 0, c)]
  (b) fidelity of the change: (patched(v) - D_orig) % 113 == (v - s) % 113,
      predicted from the frozen formula only (no donor answer as anchor)
  (c) task correctness: patched(v) == (v + c) % 113 (true law)
  (d) miswired injection: inject v' = (v+1)%113; count how often the
      output equals the prediction for v (expect ~0)
All metrics are also reported on the nonself subset (v != s) and on the
starts-on-error subset (original context a donor error), as in the doc.
"""
import json
import time

import numpy as np
import torch

import r6_common as R


def log(msg):
    print(msg, flush=True)


def score_grid(patched, unpatched, s, c):
    """patched: (113, n) outputs, patched[v, i] = output of target i with
    '=' row forced to v. unpatched: (n,) donor outputs on the targets.
    s, c: (n,) original s and c of each target.
    Returns the four comparisons + splits, over all (v, i) pairs and the
    nonself subset (v != s[i])."""
    n = len(s)
    V = np.arange(R.P)[:, None]          # (113, 1)
    S = s[None, :]                       # (1, n)
    Cc = c[None, :]                      # (1, n)
    # donor's own output at the destination (ordinary input s=v, same c):
    # unpatched index of target (s=v, c) is v*113 + c.
    dest = unpatched[V * R.P + Cc]       # (113, n)
    pred_p2 = (V + Cc) % R.P             # (113, n) p2(v, c)
    orig = unpatched[None, :]            # (1, n)
    pred_change = (V - S) % R.P          # (113, n)
    actual_change = (patched - orig) % R.P
    nonself = (V != S)                   # (113, n) bool
    starts_err = (orig != ((S + Cc) % R.P))  # (1, n) bool

    def rate(mask, ok):
        m = mask & ok
        d = mask.sum()
        return (int(m.sum()), int(d),
                float(m.sum() / d) if d else float("nan"))

    a_all = rate(np.ones_like(nonself), patched == dest)
    a_non = rate(nonself, patched == dest)
    b_all = rate(np.ones_like(nonself), actual_change == pred_change)
    b_non = rate(nonself, actual_change == pred_change)
    c_all = rate(np.ones_like(nonself), patched == pred_p2)
    c_non = rate(nonself, patched == pred_p2)
    # miswired: inject v+1, compare to the prediction for v.
    shifted = patched[(V + 1) % R.P, np.arange(n)[None, :]]  # (113, n)
    d_all = rate(np.ones_like(nonself), shifted == pred_p2)
    d_non = rate(nonself, shifted == pred_p2)
    # starts-on-error splits (nonself only).
    err_mask = nonself & starts_err
    a_err = rate(err_mask, patched == dest)
    b_err = rate(err_mask, actual_change == pred_change)
    c_err = rate(err_mask, patched == pred_p2)
    return {
        "n_patches_all": int(nonself.size),
        "n_patches_nonself": int(nonself.sum()),
        "n_targets": n,
        "n_endpoints": int(R.P * R.P),
        "a_fidelity_at_destination": {"all": a_all, "nonself": a_non,
                                      "starts_on_error": a_err},
        "b_fidelity_of_change": {"all": b_all, "nonself": b_non,
                                 "starts_on_error": b_err},
        "c_task_correctness": {"all": c_all, "nonself": c_non,
                               "starts_on_error": c_err},
        "d_miswired_injection": {"all": d_all, "nonself": d_non},
        "n_starts_on_error_nonself": int(err_mask.sum()),
    }


def main():
    t0 = time.time()
    two, ck = R.load_s2()
    log("[main] donor loaded")

    a, b, c, s = R.canonical_targets()
    at = torch.tensor(a)
    bt = torch.tensor(b)
    ct = torch.tensor(c)
    H1 = R.H1_for(two, at, bt, ct)
    log(f"[main] H1 for {len(a)} canonical targets: {tuple(H1.shape)}")
    unpatched = R.out_for(two, at, bt, ct)
    truth = ((a + b) % R.P + c) % R.P
    log(f"[main] unpatched acc vs truth on targets: "
        f"{np.mean(unpatched == truth):.6f} "
        f"({int(np.sum(unpatched != truth))} errors)")

    src = R.source_rows(two, variant=0)
    log("[main] source rows (canonical) ready")
    t1 = time.time()
    patched = R.patched_outputs(two, H1, src)
    log(f"[main] patched grid done in {time.time() - t1:.1f}s: "
        f"{patched.shape}")
    np.save("r6_patched_grid.npy", patched)
    np.save("r6_unpatched.npy", unpatched)

    res = score_grid(patched, unpatched, s, c)
    res["wall_s"] = time.time() - t0
    res["grid_wall_s"] = time.time() - t1
    with open("r6_main.json", "w") as f:
        json.dump(res, f, indent=2, sort_keys=True)
    log(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    main()
