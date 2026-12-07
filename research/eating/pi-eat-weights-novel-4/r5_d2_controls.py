"""Round 5 Direction 2 — controls for the probe-oracle pipeline.

(a) Warm mod-113 donor (donor_grok.pt, Fourier donor): the oracle
    should work there too — this checks the machinery, and the probe
    route must reproduce the warm result (program ((a+b)%113), 100%
    held-out vs the donor on all pairs).
(b) Round-4 direction-2 program-generated donor (bump net, m=113):
    extraction there is already solved cold, so this is a sanity check
    that the oracle route doesn't break on an easy case. Intermediate
    is h = a+b (0..224), decoded from the post-ReLU hidden activations.
"""
import json
import time

import numpy as np
import torch

import r5_common as C

t0 = time.time()
res = {}
logf = open("r5_d2.log", "w")


def log(msg):
    print(msg, flush=True)
    logf.write(msg + "\n")
    logf.flush()


# ------------------------------------------------ (a) warm donor
wm, ck = C.load_warm()
log(f"[warm] donor_grok loaded: d={ck['d']} heads={ck['heads']} "
    f"saved test_acc={ck.get('test_acc')}")
a, b = C.pairs(20000, seed=555)
s_true = (a.numpy() + b.numpy()) % C.P
H = C.H_warm(wm, a, b)
log(f"[warm] H {H.shape}")
net, hacc, ntr, nte = C.train_probe(H, s_true, hidden=128, steps=3000, seed=0)
res["warm"] = {"probe_s_from_H_heldout": hacc, "n_test": nte}
log(f"[warm] probe s-from-H held-out {hacc:.4f}")

a2, b2 = C.pairs(20000, seed=777)
s2 = (a2.numpy() + b2.numpy()) % C.P
res["warm"]["oracle_fresh20k_acc"] = C.probe_acc_on(
    net, C.H_warm(wm, a2, b2), s2)
log(f"[warm] oracle fresh-20k acc {res['warm']['oracle_fresh20k_acc']:.4f}")

ai, bi = C.pairs(2000, seed=1001)
yi_d = C.out_warm(wm, ai, bi)
si_or = C.probe_apply(net, C.H_warm(wm, ai, bi))
res["warm"]["oracle_induction_agreement"] = float(
    np.mean(si_or == (ai.numpy() + bi.numpy()) % C.P))
t_syn = time.time()
p, tried, sig = C.search({"a": ai.numpy(), "b": bi.numpy()}, si_or,
                         ("a", "b"), sig_n=200)
res["warm"]["program"] = {"found": p, "candidates_tried": tried,
                          "distinct_signatures": sig,
                          "wall_s": time.time() - t_syn}
log(f"[warm] program: {p} tried {tried} in {time.time()-t_syn:.0f}s")
if p:
    ap, bp = C.all_pairs()
    pv = eval(p["program"], {"__builtins__": {}},
              {"a": ap, "b": bp, "np": np})
    y_d_all = C.out_warm(wm, torch.tensor(ap), torch.tensor(bp))
    res["warm"]["verify_vs_donor_all_pairs"] = float(
        np.mean(pv == y_d_all))
    res["warm"]["verify_vs_truth_all_pairs"] = float(
        np.mean(pv == (ap + bp) % C.P))
    log(f"[warm] verify vs donor all pairs: "
        f"{res['warm']['verify_vs_donor_all_pairs']:.4f}; vs truth: "
        f"{res['warm']['verify_vs_truth_all_pairs']:.4f}")

# ------------------------------------------------ (b) bump net (D2)
net_b = C.build_bump(m=113, shape="triangular")
a, b = C.pairs(20000, seed=555)
h_true = (a.numpy() + b.numpy())  # 0..224
s_true = h_true % C.P
Hb = C.hidden_bump(net_b, a, b)
log(f"[bump] hidden {Hb.shape}")
y_b = C.out_bump(net_b, a, b)
res["bump"] = {"donor_acc_20k": float(np.mean(y_b == s_true))}
log(f"[bump] donor acc on 20k pairs: {res['bump']['donor_acc_20k']:.4f}")
net_h, hacc_h, _, _ = C.train_probe(Hb, h_true, hidden=128, steps=3000,
                                    seed=0, n_classes=225)
net_s, hacc_s, _, _ = C.train_probe(Hb, s_true, hidden=128, steps=3000,
                                    seed=0, n_classes=113)
res["bump"]["probe_h_from_hidden_heldout"] = hacc_h
res["bump"]["probe_s_from_hidden_heldout"] = hacc_s
log(f"[bump] probe h-from-hidden held-out {hacc_h:.4f}; "
    f"s-from-hidden {hacc_s:.4f}")

ai, bi = C.pairs(2000, seed=1001)
hi_or = C.probe_apply(net_h, C.hidden_bump(net_b, ai, bi))
hi_true = (ai.numpy() + bi.numpy())
res["bump"]["oracle_h_induction_agreement"] = float(
    np.mean(hi_or == hi_true))
t_syn = time.time()
p1, tried1, sig1 = C.search({"a": ai.numpy(), "b": bi.numpy()}, hi_or,
                            ("a", "b"), sig_n=200)
res["bump"]["p1"] = {"found": p1, "candidates_tried": tried1,
                     "distinct_signatures": sig1,
                     "wall_s": time.time() - t_syn}
log(f"[bump] p1 (a,b)->oracle h: {p1} tried {tried1}")
t_syn = time.time()
p2, tried2, sig2 = C.search({"h": hi_or},
                            C.out_bump(net_b, ai, bi),
                            ("h",), sig_n=200)
res["bump"]["p2"] = {"found": p2, "candidates_tried": tried2,
                     "distinct_signatures": sig2,
                     "wall_s": time.time() - t_syn}
log(f"[bump] p2 (oracle h)->donor y: {p2} tried {tried2}")
if p1 and p2:
    ap, bp = C.all_pairs()
    h_all = eval(p1["program"], {"__builtins__": {}},
                 {"a": ap, "b": bp, "np": np})
    y_all = eval(p2["program"], {"__builtins__": {}},
                 {"h": h_all, "np": np})
    y_d_all = C.out_bump(net_b, torch.tensor(ap), torch.tensor(bp))
    res["bump"]["verify_vs_donor_all_pairs"] = float(
        np.mean(y_all == y_d_all))
    res["bump"]["verify_vs_truth_all_pairs"] = float(
        np.mean(y_all == (ap + bp) % C.P))
    res["bump"]["p1_vs_true_h_all_pairs"] = float(
        np.mean(h_all == (ap + bp)))
    log(f"[bump] verify composed vs donor all pairs: "
        f"{res['bump']['verify_vs_donor_all_pairs']:.4f}; vs truth: "
        f"{res['bump']['verify_vs_truth_all_pairs']:.4f}")

res["wall_s"] = time.time() - t0
with open("r5_d2.json", "w") as f:
    json.dump(res, f, indent=2)
log(f"[d2] DONE wall {res['wall_s']:.0f}s")
