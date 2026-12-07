"""Round 6 step 1 — freeze the commitment (same spirit as
frozen-interventions.json): donor identity, recovered program, and the
defined intervention site. No donor execution enters the frozen program
itself (the program is round 5's, quoted); the donor accuracy check is
a verification of the checkpoint identity, recorded alongside.
"""
import hashlib
import json
import time

import numpy as np
import torch

import r6_common as R

DONOR_PATH = "../pi-eat-weights-novel-3/donor_s2.pt"


def log(msg):
    print(msg, flush=True)


def main():
    t0 = time.time()
    two, ck = R.load_s2(DONOR_PATH)
    log(f"[freeze] donor d={ck['d']} keys={sorted(ck.keys())}")

    # Checkpoint identity + fresh-20k accuracy (seed 4242 = round 5).
    a, b, c = R.C.triples(20000, seed=4242)
    pred = R.out_for(two, a, b, c)
    truth = ((a.numpy() + b.numpy()) % R.P + c.numpy()) % R.P
    acc = float(np.mean(pred == truth))
    n_err = int(np.sum(pred != truth))
    log(f"[freeze] donor fresh-20k acc {acc:.5f} errors {n_err} "
        f"(round 5: 0.99985, 3)")

    # All-triples accuracy (donor's own error count, for the report).
    aa, bb, cc = R.C.all_triples()
    pred_all = R.out_for(two, torch.tensor(aa), torch.tensor(bb),
                         torch.tensor(cc))
    truth_all = ((aa + bb) % R.P + cc) % R.P
    acc_all = float(np.mean(pred_all == truth_all))
    n_err_all = int(np.sum(pred_all != truth_all))
    log(f"[freeze] donor all-triples acc {acc_all:.6f} errors {n_err_all} "
        f"(round 5: 0.999893, 155)")

    frozen = {
        "donor": {
            "checkpoint": "donor_s2.pt (round-4 curriculum donor, "
                          "stage 2, layer 1 frozen from stage-1 donor)",
            "checkpoint_sha256": R.sha256_file(DONOR_PATH),
            "architecture": "TwoLayer transformer, d=128, heads=4, "
                            "sequence [a, b, c, '='], P=113",
            "function": "f(a,b,c) = ((a+b)%113 + c)%113",
            "test_acc_fresh20k_seed4242": acc,
            "test_errors_fresh20k": n_err,
            "test_acc_all_triples": acc_all,
            "test_errors_all_triples": n_err_all,
            "stage1": {"grok_step": 5500, "test_acc": 1.0},
            "stage2": {"grok_step": 1000, "test_acc": 0.99995},
        },
        "recovered_program": {
            "p1": {"program": "((a + b) % 113)", "nodes": 5,
                   "candidates_tried": 20763,
                   "source": "round 5 r5_d1.json (probe-oracle synthesis)"},
            "p2": {"program": "((s + c) % 113)", "nodes": 5,
                   "candidates_tried": 20763,
                   "source": "round 5 r5_d1.json (probe-oracle synthesis)"},
            "composed_vs_true_all_triples": 1.0,
            "composed_vs_true_n_wrong": 0,
            "composed_vs_donor_all_triples": 0.999893,
            "flat_warm_program": "((a + (b + c)) % 113)",
            "flat_warm_nodes": 7,
            "flat_warm_candidates_tried": 2912540,
        },
        "intervention_site": {
            "site": "layer-1 hidden state at the '=' position "
                    "(row 3 of the 4-position sequence), 128-dim",
            "probe": "round-5 MLP probe (hidden 128, 3000 steps) decodes "
                     "s from this row at held-out 1.0000 (n_test 4000); "
                     "a 0.5523, b 0.5505, c 0.0108 from the same row",
            "method": "activation patching: replace the '=' row of the "
                      "target's H1 with the '=' row from a donor run on "
                      "an ordinary input whose TRUE s equals the forced "
                      "value v; rows 0-2 (a, b, c positions) stay the "
                      "target's own; run layer 2 on the patched H1",
            "source_rule": "canonical source (a'=v, b'=0, c'=0); "
                           "invariance variants (0,v,0), (1,(v-1)%113,0), "
                           "((v-1)%113,1,0)",
            "target_rule": "canonical target (a=s, b=0, c) for all "
                           "(s, c) in 0..112 x 0..112 (12,769 targets)",
            "caveat": "every s is reachable by some ordinary input, so a "
                      "forced endpoint can also be reached by an ordinary "
                      "input — the patch tests causal routing through the "
                      "'=' row, not an off-manifold state. Layer 2's "
                      "attention reads all four H1 rows, so the target's "
                      "own a/b rows remain present under the patch; if "
                      "layer 2 reads a/b directly, the patch cannot move "
                      "the output. The borrowed '=' row may also carry "
                      "partial a'/b' information (probe decodes a/b at "
                      "~0.55). Both confounds are measured by invariance "
                      "checks, not assumed away.",
        },
        "comparisons": {
            "a_fidelity_at_destination": "patched output == donor's own "
                "unpatched output on an ordinary input with s=v, same c",
            "b_fidelity_of_change": "patched change (patched - original "
                "donor output) % 113 == (v - s_orig) % 113, predicted "
                "from the frozen formula only (no donor answer as anchor)",
            "c_task_correctness": "patched output == (v + c) % 113 "
                "(true law)",
            "d_miswired_injection": "inject v' = (v+1)%113 instead; count "
                "how often the output equals the prediction for v "
                "(should be ~0: p2(v+1,c) != p2(v,c) always)",
        },
    }
    with open("frozen-round6.json", "w") as f:
        json.dump(frozen, f, indent=2, sort_keys=True)
        f.write("\n")
    sha = R.sha256_file("frozen-round6.json")
    log(f"[freeze] wrote frozen-round6.json sha256={sha}")
    log(f"[freeze] wall {time.time() - t0:.1f}s")
    return {"frozen_sha256": sha, "donor_acc_fresh20k": acc,
            "donor_errors_fresh20k": n_err,
            "donor_acc_all_triples": acc_all,
            "donor_errors_all_triples": n_err_all}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
