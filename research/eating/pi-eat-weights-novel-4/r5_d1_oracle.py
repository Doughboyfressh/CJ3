"""Round 5 Direction 1 — probe-oracle extraction on the curriculum donor.

donor_s2.pt: 2-layer transformer, f(a,b,c) = ((a+b)%113 + c)%113,
layer 1 frozen from a grokked stage-1 donor. Round 4 proved the
intermediate s=(a+b)%113 is decodable from layer-1 hidden state H1 at
1.0000 by an MLP probe, while no linear/Fourier method can see it.
Here the probe becomes the ORACLE for synthesis:

  1. Train MLP probes (replication of round 4, in this round's files).
  2. Capacity sweep: how small can the s-from-H1 probe be?
  3. Fresh-seed oracle evaluation (generalisation of the probe).
  4. Synthesis: p1(a,b) -> oracle s; p2(oracle s, c) -> donor y.
  5. Verification: p1 vs true s on all pairs; p2 vs true y on all
     triples; composed program vs TRUE function on all 1,442,897
     triples (100% bar) and vs the donor (expect agreement = donor
     accuracy 0.9999, disagreements exactly on the donor's own errors).
  6. Flat-warm control: same enumerator, no probe, (a,b,c) -> donor y,
     sizes <= 7. The true program is size 9; flat warm must fail.

The 100% bar is on the TRUE function (the donor is 0.9999, not 1.0 —
the D3 precedent: the program is the true function, the donor is wrong
on ~4 pairs per 20k). Program-vs-donor agreement is reported
separately and must equal the donor's own accuracy.
"""
import json
import time

import numpy as np
import torch

import r5_common as C

t0 = time.time()
res = {}
logf = open("r5_d1.log", "w")


def log(msg):
    print(msg, flush=True)
    logf.write(msg + "\n")
    logf.flush()


# --- 1. load donor, verify accuracy on fresh triples
two, ck = C.load_s2()
log(f"[d1] donor_s2 loaded: d={ck['d']} saved test_acc={ck['test_acc']:.4f}")
a, b, c = C.triples(20000, seed=4242)
y_d = C.out_two(two, a, b, c)
y_t = ((a.numpy() + b.numpy()) % C.P + c.numpy()) % C.P
acc = float(np.mean(y_d == y_t))
res["donor_test_acc_fresh20k"] = acc
res["donor_errors_fresh20k"] = int(np.sum(y_d != y_t))
log(f"[d1] donor fresh-20k acc {acc:.4f} errors {int(np.sum(y_d != y_t))}")

# --- 2. hidden states (seed 555 = round-4 probe seed, for comparability)
a, b, c = C.triples(20000, seed=555)
s = (a.numpy() + b.numpy()) % C.P
y = ((s + c.numpy()) % C.P)
H1 = C.H1_two(two, a, b, c)
H2 = C.H2_two(two, a, b, c)
log(f"[d1] H1 {H1.shape} H2 {H2.shape} extracted in {time.time()-t0:.0f}s")

# --- 3. probes (replication)
res["probes"] = {}
for tag, X, yy in (("s_from_H1", H1, s),
                   ("a_from_H1", H1, a.numpy()),
                   ("b_from_H1", H1, b.numpy()),
                   ("c_from_H1", H1, c.numpy()),
                   ("y_from_H2", H2, y)):
    net, hacc, ntr, nte = C.train_probe(X, yy, hidden=128, steps=3000, seed=0)
    res["probes"][tag] = {"heldout_acc": hacc, "n_train": ntr, "n_test": nte}
    log(f"[probe] {tag}: held-out {hacc:.4f} (n_test {nte})")
    if tag == "s_from_H1":
        oracle = net

# --- 4. capacity sweep: s from H1
res["capacity_sweep"] = {}
for hidden in (4, 8, 16, 32, 64, 128):
    _, hacc, _, _ = C.train_probe(H1, s, hidden=hidden, steps=2000, seed=0)
    res["capacity_sweep"][hidden] = hacc
    log(f"[sweep] s-from-H1 hidden {hidden}: held-out {hacc:.4f}")

# --- 5. fresh-seed oracle evaluation
a2, b2, c2 = C.triples(20000, seed=777)
s2 = (a2.numpy() + b2.numpy()) % C.P
H1_fresh = C.H1_two(two, a2, b2, c2)
fresh_acc = C.probe_acc_on(oracle, H1_fresh, s2)
res["oracle_fresh20k_acc"] = fresh_acc
log(f"[oracle] fresh-20k decode acc {fresh_acc:.4f}")

# --- 6. oracle synthesis (induction set, fresh seed)
ai, bi, ci = C.triples(2000, seed=1001)
si_true = (ai.numpy() + bi.numpy()) % C.P
yi_d = C.out_two(two, ai, bi, ci)
H1_ind = C.H1_two(two, ai, bi, ci)
si_or = C.probe_apply(oracle, H1_ind)
res["oracle_induction_agreement"] = float(np.mean(si_or == si_true))
res["oracle_induction_n"] = 2000
log(f"[oracle] induction-set agreement vs true s: "
    f"{res['oracle_induction_agreement']:.4f}")

t_syn = time.time()
env1 = {"a": ai.numpy(), "b": bi.numpy()}
p1, tried1, sig1 = C.search(env1, si_or, ("a", "b"), sig_n=200)
res["p1"] = {"found": p1, "candidates_tried": tried1,
             "distinct_signatures": sig1, "wall_s": time.time() - t_syn}
log(f"[synth] p1: {p1} tried {tried1} in {time.time()-t_syn:.0f}s")

t_syn = time.time()
env2 = {"s": si_or, "c": ci.numpy()}
p2, tried2, sig2 = C.search(env2, yi_d, ("s", "c"), sig_n=200)
res["p2"] = {"found": p2, "candidates_tried": tried2,
             "distinct_signatures": sig2, "wall_s": time.time() - t_syn}
log(f"[synth] p2: {p2} tried {tried2} in {time.time()-t_syn:.0f}s")

# --- 7. verification
res["verification"] = {}
if p1 and p2:
    ap, bp = C.all_pairs()
    s_true_all = (ap + bp) % C.P
    # evaluate the found program texts directly (numpy semantics; the
    # enumerator's safe-% differs only on zero divisors, and the found
    # programs divide only by the constant 113).
    def ev(prog, env):
        return eval(prog, {"__builtins__": {}},
                    {**{k: v for k, v in env.items()}, "np": np})
    p1_all = ev(p1["program"], {"a": ap, "b": bp})
    res["verification"]["p1_vs_true_s_all_pairs"] = float(
        np.mean(p1_all == s_true_all))
    res["verification"]["p1_all_pairs_n"] = 12769
    log(f"[verify] p1 vs true s on all 12,769 pairs: "
        f"{res['verification']['p1_vs_true_s_all_pairs']:.4f}")

    def comp_fn(aa, bb, cc):
        s_hat = ev(p1["program"], {"a": aa, "b": bb})
        return ev(p2["program"], {"s": s_hat, "c": cc})

    match_truth, n_wrong, wrong_ex = C.verify_triples(
        comp_fn, lambda aa, bb, cc: ((aa + bb) % C.P + cc) % C.P)
    res["verification"]["composed_vs_truth"] = match_truth
    res["verification"]["composed_vs_truth_n_wrong"] = n_wrong
    res["verification"]["composed_vs_truth_wrong_sample"] = wrong_ex
    log(f"[verify] composed vs TRUE function on all triples: "
        f"{match_truth:.6f} wrong {n_wrong}")

    # composed vs donor on all triples
    aT, bT, cT = C.all_triples()
    y_donor_all = C.out_two(two, torch.tensor(aT), torch.tensor(bT),
                            torch.tensor(cT))
    y_truth_all = ((aT + bT) % C.P + cT) % C.P
    y_comp_all = comp_fn(aT, bT, cT)
    res["verification"]["composed_vs_donor"] = float(
        np.mean(y_comp_all == y_donor_all))
    res["verification"]["donor_vs_truth_all"] = float(
        np.mean(y_donor_all == y_truth_all))
    res["verification"]["donor_errors_all_triples"] = int(
        np.sum(y_donor_all != y_truth_all))
    # disagreements must coincide with donor errors
    dis = y_comp_all != y_donor_all
    derr = y_donor_all != y_truth_all
    res["verification"]["disagreement_eq_donor_error"] = bool(
        np.array_equal(dis, derr))
    res["verification"]["composed_agrees_with_truth_where_donor_wrong"] = \
        bool(np.all(y_comp_all[derr] == y_truth_all[derr]))
    log(f"[verify] composed vs donor: "
        f"{res['verification']['composed_vs_donor']:.6f}; "
        f"donor vs truth: {res['verification']['donor_vs_truth_all']:.6f}; "
        f"donor errors {res['verification']['donor_errors_all_triples']}; "
        f"disagreement==donor-error: "
        f"{res['verification']['disagreement_eq_donor_error']}")
else:
    log("[verify] SKIPPED — p1 or p2 not found")

# --- 8. flat-warm control: no probe, (a,b,c) -> donor y, sizes <= 7
t_flat = time.time()
env3 = {"a": ai.numpy(), "b": bi.numpy(), "c": ci.numpy()}
flat, tried3, sig3 = C.search(env3, yi_d, ("a", "b", "c"), sig_n=128)
res["flat_warm_control"] = {"found": flat, "candidates_tried": tried3,
                            "distinct_signatures": sig3,
                            "wall_s": time.time() - t_flat,
                            "sizes": [1, 3, 5, 7]}
log(f"[flat] flat warm (a,b,c)->donor y, sizes<=7: found={flat} "
    f"tried {tried3} in {time.time()-t_flat:.0f}s")

res["wall_s"] = time.time() - t0
with open("r5_d1.json", "w") as f:
    json.dump(res, f, indent=2)
log(f"[d1] DONE wall {res['wall_s']:.0f}s")
