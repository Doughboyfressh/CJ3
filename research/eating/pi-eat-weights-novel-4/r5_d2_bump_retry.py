"""Round 5 Direction 2b — bump-net retry with a longer-trained probe.

The standard recipe (hidden 128, 3000 steps) gave h-from-hidden 0.8652
and synthesis failed. Diagnostic showed hidden-128/8000-steps reaches
0.9998, and a direct count decode is 1.0 — the information is there,
the probe was undertrained. Retry the full oracle pipeline with the
8000-step probe. Note the exact-match bar: the oracle must be perfect
on ALL 2000 induction points, so even 0.9998 may fail (~0.4 expected
errors per 2000).
"""
import json
import time

import numpy as np
import torch

import r5_common as C

t0 = time.time()
res = {}
logf = open("r5_d2_bump_retry.log", "w")


def log(msg):
    print(msg, flush=True)
    logf.write(msg + "\n")
    logf.flush()


net_b = C.build_bump(m=113, shape="triangular")
a, b = C.pairs(20000, seed=555)
h_true = (a.numpy() + b.numpy())
Hb = C.hidden_bump(net_b, a, b)
net, hacc, ntr, nte = C.train_probe(Hb, h_true, hidden=128, steps=8000,
                                    seed=0, n_classes=225)
res["probe_h_8000_heldout"] = hacc
log(f"[retry] h-probe 8000 steps held-out {hacc:.4f}")

ai, bi = C.pairs(2000, seed=1001)
hi_or = C.probe_apply(net, C.hidden_bump(net_b, ai, bi))
hi_true = (ai.numpy() + bi.numpy())
res["oracle_induction_agreement"] = float(np.mean(hi_or == hi_true))
res["oracle_induction_errors"] = int(np.sum(hi_or != hi_true))
log(f"[retry] oracle induction agreement {res['oracle_induction_agreement']:.4f} "
    f"errors {res['oracle_induction_errors']}/2000")

t_syn = time.time()
p1, tried1, sig1 = C.search({"a": ai.numpy(), "b": bi.numpy()}, hi_or,
                            ("a", "b"), sig_n=200)
res["p1"] = {"found": p1, "candidates_tried": tried1,
             "distinct_signatures": sig1, "wall_s": time.time() - t_syn}
log(f"[retry] p1: {p1} tried {tried1} in {time.time()-t_syn:.0f}s")
t_syn = time.time()
p2, tried2, sig2 = C.search({"h": hi_or},
                            C.out_bump(net_b, ai, bi),
                            ("h",), sig_n=200)
res["p2"] = {"found": p2, "candidates_tried": tried2,
             "distinct_signatures": sig2, "wall_s": time.time() - t_syn}
log(f"[retry] p2: {p2} tried {tried2} in {time.time()-t_syn:.0f}s")
if p1 and p2:
    ap, bp = C.all_pairs()
    h_all = eval(p1["program"], {"__builtins__": {}},
                 {"a": ap, "b": bp, "np": np})
    y_all = eval(p2["program"], {"__builtins__": {}},
                 {"h": h_all, "np": np})
    y_d_all = C.out_bump(net_b, torch.tensor(ap), torch.tensor(bp))
    res["verify_vs_donor_all_pairs"] = float(np.mean(y_all == y_d_all))
    log(f"[retry] verify vs donor all pairs: "
        f"{res['verify_vs_donor_all_pairs']:.4f}")

res["wall_s"] = time.time() - t0
with open("r5_d2_bump_retry.json", "w") as f:
    json.dump(res, f, indent=2)
log(f"[retry] DONE wall {res['wall_s']:.0f}s")
