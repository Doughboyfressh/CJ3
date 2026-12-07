"""Round 5 Direction 3 — nulls (mandatory).

The oracle route must fail on all of these, or the bar is wrong:
  (a) random-weight donor: probe must be at chance, synthesis from
      its oracle must find nothing.
  (b) shuffled-weight donor (donor_s2 with all parameters shuffled):
      same.
  (c) shuffled probe targets: probe trained on (H1_s2, randomly
      permuted s labels) — decode must be chance, synthesis from that
      oracle must fail. (Labels are permuted per-sample, destroying the
      mapping while preserving the marginal — a fixed relabelling would
      still be learnable and is NOT the right null.)
  (d) flat-warm scan on the random donor's outputs (bonus check that
      the 3-variable enumerator finds nothing on random labels).
"""
import json
import time

import numpy as np
import torch

import r5_common as C

t0 = time.time()
res = {}
logf = open("r5_d3.log", "w")


def log(msg):
    print(msg, flush=True)
    logf.write(msg + "\n")
    logf.flush()


CHANCE = 1.0 / C.P

# induction set shared across nulls (fresh seed)
ai, bi, ci = C.triples(2000, seed=1001)
si_true = (ai.numpy() + bi.numpy()) % C.P


def oracle_pipeline(two, tag, H1_ind):
    """Probe s from H1 (fresh 20k triples, seed 555) + synthesis from
    the oracle on the induction set. Returns dict."""
    out = {}
    a, b, c = C.triples(20000, seed=555)
    s = (a.numpy() + b.numpy()) % C.P
    H1 = C.H1_two(two, a, b, c)
    net, hacc, ntr, nte = C.train_probe(H1, s, hidden=128, steps=3000,
                                        seed=0)
    out["probe_s_from_H1_heldout"] = hacc
    out["probe_n_test"] = nte
    log(f"[null:{tag}] probe held-out {hacc:.4f} (chance {CHANCE:.4f})")
    oracle_out = C.probe_apply(net, H1_ind)
    out["oracle_induction_agreement_vs_true_s"] = float(
        np.mean(oracle_out == si_true))
    t_syn = time.time()
    p, tried, sig = C.search({"a": ai.numpy(), "b": bi.numpy()},
                             oracle_out, ("a", "b"), sig_n=200)
    out["synthesis"] = {"found": p, "candidates_tried": tried,
                        "distinct_signatures": sig,
                        "wall_s": time.time() - t_syn}
    log(f"[null:{tag}] synthesis from oracle: found={p} tried {tried} "
        f"in {time.time()-t_syn:.0f}s")
    return out


# (a) random-weight donor
two_r = C.random_two(d=128, seed=123)
H1_ind_r = C.H1_two(two_r, ai, bi, ci)
res["random_donor"] = oracle_pipeline(two_r, "random", H1_ind_r)
# flat-warm scan on the random donor's outputs
t_flat = time.time()
yi_r = C.out_two(two_r, ai, bi, ci)
flat, tried, sig = C.search(
    {"a": ai.numpy(), "b": bi.numpy(), "c": ci.numpy()}, yi_r,
    ("a", "b", "c"), sig_n=128)
res["random_donor"]["flat_warm"] = {
    "found": flat, "candidates_tried": tried, "distinct_signatures": sig,
    "wall_s": time.time() - t_flat}
log(f"[null:random] flat warm: found={flat} tried {tried} "
    f"in {time.time()-t_flat:.0f}s")

# (b) shuffled-weight donor_s2
two_s2, _ = C.load_s2()
two_sh = C.shuffle_model(two_s2, seed=123)
H1_ind_sh = C.H1_two(two_sh, ai, bi, ci)
res["shuffled_donor"] = oracle_pipeline(two_sh, "shuffled", H1_ind_sh)

# (c) shuffled probe targets on the REAL donor_s2 hidden states
a, b, c = C.triples(20000, seed=555)
s = (a.numpy() + b.numpy()) % C.P
H1 = C.H1_two(two_s2, a, b, c)
rng = np.random.default_rng(0)
s_shuf = rng.permutation(s)
net, hacc, ntr, nte = C.train_probe(H1, s_shuf, hidden=128, steps=3000,
                                    seed=0)
H1_ind = C.H1_two(two_s2, ai, bi, ci)
oracle_out = C.probe_apply(net, H1_ind)
t_syn = time.time()
p, tried, sig = C.search({"a": ai.numpy(), "b": bi.numpy()}, oracle_out,
                         ("a", "b"), sig_n=200)
res["shuffled_targets"] = {
    "probe_heldout": hacc, "probe_n_test": nte,
    "oracle_induction_agreement_vs_true_s": float(
        np.mean(oracle_out == si_true)),
    "synthesis": {"found": p, "candidates_tried": tried,
                  "distinct_signatures": sig, "wall_s": time.time() - t_syn}}
log(f"[null:shuffled-targets] probe held-out {hacc:.4f} "
    f"(chance {CHANCE:.4f}); synthesis found={p} tried {tried}")

res["wall_s"] = time.time() - t0
with open("r5_d3.json", "w") as f:
    json.dump(res, f, indent=2)
log(f"[d3] DONE wall {res['wall_s']:.0f}s")
