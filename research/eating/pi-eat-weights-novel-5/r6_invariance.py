"""Round 6 invariance checks — the two confounds in the frozen file,
measured, not assumed.

(1) Target (a,b) invariance: does the patched output depend on the
    target's own (a,b) beyond s? If layer 2 reads a/b rows directly, the
    patch cannot isolate s and outputs will vary across (a,b) pairs that
    share s.
(2) Source invariance: does the patched output depend on WHICH ordinary
    input supplied the borrowed '=' row (same v, different (a',b'))? The
    borrowed row may carry partial a'/b' information (round 5: probe
    decodes a/b from H1 at ~0.55).

Sample: 2000 random (s, c, v) combos, seed fixed. For each combo, 4
variants; report (i) fraction of combos where all 4 variant outputs
agree, (ii) fraction where the agreed/common output equals p2(v,c),
(iii) the distribution of the number of distinct outputs per combo.
"""
import json
import time

import numpy as np
import torch

import r6_common as R


def log(msg):
    print(msg, flush=True)


def ab_variants(s):
    """Four (a, b) pairs with (a+b)%113 == s, deduplicated."""
    vs = [(int(s), 0), (0, int(s)), (1, (int(s) - 1) % R.P),
          ((int(s) - 1) % R.P, 1)]
    seen = set()
    out = []
    for ab in vs:
        if ab not in seen:
            seen.add(ab)
            out.append(ab)
    return out


@torch.no_grad()
def patch_one(two, H1_tgt, src_row):
    """Layer-2 argmax for one target H1 (4, d) with '=' row = src_row."""
    H = H1_tgt.clone()
    H[-1, :] = src_row
    return int(R.layer2_logits(two, H.unsqueeze(0)).argmax(-1).item())


def main():
    t0 = time.time()
    two, ck = R.load_s2()
    rng = np.random.default_rng(20261207)
    n = 2000
    s = rng.integers(0, R.P, n)
    c = rng.integers(0, R.P, n)
    v = rng.integers(0, R.P, n)

    srcs = [R.source_rows(two, variant=k) for k in range(4)]

    # --- (1) target (a,b) invariance (canonical source, variant 0)
    agree1 = 0
    agree_p2_1 = 0
    distinct_counts_1 = []
    for i in range(n):
        outs = []
        for (a_, b_) in ab_variants(s[i]):
            H1 = R.H1_for(two, torch.tensor([a_]), torch.tensor([b_]),
                          torch.tensor([c[i]]))
            outs.append(patch_one(two, H1[0], srcs[0][v[i]]))
        distinct_counts_1.append(len(set(outs)))
        if len(set(outs)) == 1:
            agree1 += 1
            if outs[0] == (int(v[i]) + int(c[i])) % R.P:
                agree_p2_1 += 1
    # --- (2) source invariance (canonical target (a=s, b=0))
    agree2 = 0
    agree_p2_2 = 0
    distinct_counts_2 = []
    for i in range(n):
        H1 = R.H1_for(two, torch.tensor([int(s[i])]), torch.tensor([0]),
                      torch.tensor([int(c[i])]))
        outs = [patch_one(two, H1[0], srcs[k][v[i]]) for k in range(4)]
        distinct_counts_2.append(len(set(outs)))
        if len(set(outs)) == 1:
            agree2 += 1
            if outs[0] == (int(v[i]) + int(c[i])) % R.P:
                agree_p2_2 += 1

    def dist_summary(counts):
        vals, cnts = np.unique(counts, return_counts=True)
        return {str(int(k)): int(v) for k, v in zip(vals, cnts)}

    res = {
        "n_sample": n,
        "target_ab_invariance": {
            "all_variants_agree": agree1,
            "fraction_agree": agree1 / n,
            "agree_and_equal_p2": agree_p2_1,
            "fraction_agree_and_equal_p2": agree_p2_1 / n,
            "distinct_outputs_per_combo": dist_summary(distinct_counts_1),
        },
        "source_invariance": {
            "all_variants_agree": agree2,
            "fraction_agree": agree2 / n,
            "agree_and_equal_p2": agree_p2_2,
            "fraction_agree_and_equal_p2": agree_p2_2 / n,
            "distinct_outputs_per_combo": dist_summary(distinct_counts_2),
        },
        "wall_s": time.time() - t0,
    }
    with open("r6_invariance.json", "w") as f:
        json.dump(res, f, indent=2, sort_keys=True)
    log(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    main()
