"""Round 5 Direction 3 fix-up (retry) — shuffled-donor null, corrected bar.

The original run's shuffled null "found" the constant program
(113 - (5*5)) = 88, because the probe collapsed to predicting 88 for
all 2000 induction points (verified: 1 distinct oracle value). The bar
was wrong: constant programs must be excluded (r5_common.search now
has require_vars=True by default). Re-run the shuffled pipeline with
the fixed bar. The old-bar degenerate hit is already recorded in
r5_d3.json; this script runs only the fixed-bar search, with a
smaller signature and freed matrices to stay inside the host's
memory limit (a previous attempt was OOM-killed).
"""
import gc
import json
import time

import numpy as np
import torch
from collections import Counter

import r5_common as C

t0 = time.time()
res = {}
logf = open("r5_d3_shuffled_fix.log", "w")


def log(msg):
    print(msg, flush=True)
    logf.write(msg + "\n")
    logf.flush()


two_s2, _ = C.load_s2()
two_sh = C.shuffle_model(two_s2, seed=123)
ai, bi, ci = C.triples(2000, seed=1001)
si_true = (ai.numpy() + bi.numpy()) % C.P
a, b, c = C.triples(20000, seed=555)
s = (a.numpy() + b.numpy()) % C.P
H1 = C.H1_two(two_sh, a, b, c)
net, hacc, ntr, nte = C.train_probe(H1, s, hidden=128, steps=3000, seed=0)
res["probe_s_from_H1_heldout"] = hacc
log(f"[fix] shuffled probe held-out {hacc:.4f} (chance {1/113:.4f})")
H1_ind = C.H1_two(two_sh, ai, bi, ci)
oracle_out = C.probe_apply(net, H1_ind)
cnt = Counter(oracle_out.tolist())
res["oracle_distinct_values"] = len(cnt)
res["oracle_mode"] = cnt.most_common(1)[0]
res["oracle_induction_agreement_vs_true_s"] = float(
    np.mean(oracle_out == si_true))
log(f"[fix] oracle distinct values {len(cnt)}, mode {cnt.most_common(1)[0]}; "
    f"agreement vs true s "
    f"{res['oracle_induction_agreement_vs_true_s']:.4f}")
# free the heavy objects before the memory-hungry enumeration
del H1, H1_ind, net, two_s2, two_sh
gc.collect()
t_syn = time.time()
p, tried, sig = C.search({"a": ai.numpy(), "b": bi.numpy()}, oracle_out,
                         ("a", "b"), sig_n=100, require_vars=True)
res["synthesis_fixed_bar"] = {"found": p, "candidates_tried": tried,
                              "distinct_signatures": sig,
                              "wall_s": time.time() - t_syn,
                              "sig_n": 100}
log(f"[fix] synthesis with fixed bar (no constants): found={p} "
    f"tried {tried} in {time.time()-t_syn:.0f}s")

res["wall_s"] = time.time() - t0
with open("r5_d3_shuffled_fix.json", "w") as f:
    json.dump(res, f, indent=2)
log(f"[fix] DONE wall {res['wall_s']:.0f}s")
