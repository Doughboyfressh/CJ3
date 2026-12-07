"""Step 1 — COLD extraction of an arbitrary mapping from MLP weights.

COLD RULE (auditable): this script loads only weight tensors from the
checkpoint and does linear algebra on them. It never instantiates the model,
never runs a forward pass, never evaluates the donor on any input, and never
looks at the stored permutation (the ground truth). The ONLY script allowed
to run the donor or read the permutation is s1_verify.py.

Donor: 1-hidden-layer MLP on one-hot(a), a in {0..p-1}, output pi(a), pi a
fixed random permutation. Hidden unit h has key = row h of W1 (plus bias
b1[h]) and value = column h of W2. For one-hot input a, unit h fires iff
W1[h,a] + b1[h] > 0, so its KEYSET K_h = {a : W1[h,a] + b1[h] > 0} is a
pure weight property — no input need ever be evaluated.

Extraction:
  * full rule program: logits(a) = b2 + sum_{h: a in K_h} v_h. This is the
    network rewritten as key->value rules. Its match vs the donor is a
    REPLICATION check (it must be 100% by construction; if not, a bug).
  * clean units: |K_h| == 1 — a unit keyed to exactly one input. These are
    the DISCRETE, readable pairs. Clean-only program uses clean units only;
    inputs with no clean unit are ABSTAIN.
  * the result is the clean coverage and clean accuracy (measured in
    s1_verify.py): if the clean subset alone recovers the table, the mapping
    is stored as discrete pairs and cold reading works. If keysets are large
    and diffuse, the mapping is a distributed code and cold reading fails.

Nulls (weight-only transforms):
  * shuffle-values: permute W2 columns (break key-value pairings). Keysets
    unchanged; the derived table must change (it must track the weights).
  * random: Gaussian matrices matched in shape/std. Keysets are ~Binomial
    random subsets; there should be no discrete structure (no singletons),
    so extraction abstains.
"""
import argparse, json, math, time
import torch

torch.set_num_threads(2)

def load_state(path):
    ck = torch.load(path, map_location="cpu")
    return ck

def keysets(W1, b1):
    """K_h = {a : W1[h,a] + b1[h] > 0}. Returns bool matrix (H, p)."""
    return (W1 + b1[:, None]) > 0

def derive_table(W1, b1, W2, b2, clean_only=False):
    """Derive the lookup table from key->value rules. Returns:
    table (LongTensor p, -1 = abstain), coverage, keyset-size stats.

    NOTE (bug fix vs first version): the ReLU unit's contribution is the
    GRADED activation v_h * relu(k_h[a] + b1[h]), not the binary v_h.
    The keyset K_h = {a : pre > 0} is still the discrete structure; the
    value is scaled by the pre-activation magnitude. With the scaling, the
    full rule program is the network rewritten and must replicate it 100%.
    """
    pre = W1 + b1[:, None]                 # (H, p) pre-activations
    K = pre > 0                            # (H, p) bool keysets
    act = torch.relu(pre)                  # (H, p) graded activations
    ksizes = K.sum(dim=1)                  # (H,)
    H, p = K.shape
    if clean_only:
        use = (ksizes == 1)                # (H,) bool
    else:
        use = torch.ones(H, dtype=torch.bool)
    # logits[a, c] = b2[c] + sum_h W2[c, h] * act[h, a]
    logits = b2[None, :] + (W2.double()[:, use] @ act[use, :]).T  # (p, p)
    covered = (act[use, :] > 0).sum(dim=0) > 0
    table = torch.where(covered, logits.argmax(dim=1),
                        torch.full((p,), -1, dtype=torch.long))
    return {
        "table": table,
        "covered": covered,
        "n_units_used": int(use.sum()),
        "n_clean": int((ksizes == 1).sum()),
        "n_dead": int((ksizes == 0).sum()),
        "keyset_size_median": float(ksizes.double().median()),
        "keyset_size_mean": float(ksizes.double().mean()),
        "keyset_size_max": int(ksizes.max()),
        "keyset_size_frac_singleton": float((ksizes == 1).float().mean()),
        "keyset_size_frac_le3": float((ksizes <= 3).float().mean()),
        "keyset_size_frac_gt_half": float((ksizes > W1.shape[1] // 2).float().mean()),
    }

def random_like(W, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(W.shape, generator=g, dtype=W.dtype) * W.std()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", default="/home/hatch/workspace/pi-eat-weights-cold-2/donor_perm_h256_wd1.pt")
    ap.add_argument("--out", default="/home/hatch/workspace/pi-eat-weights-cold-2/s1_programs.json")
    args = ap.parse_args()
    t0 = time.time()
    ck = load_state(args.donor)
    sd = ck["state"]
    W1 = sd["0.weight"].double()   # (H, p)
    b1 = sd["0.bias"].double()
    W2 = sd["2.weight"].double()   # (p, H)
    b2 = sd["2.bias"].double()
    p, H = W1.shape[1], W1.shape[0]
    res = {"donor": args.donor, "p": p, "hidden": H,
           "wd": ck.get("wd"), "seed": ck.get("seed"),
           "perm_seed": ck.get("perm_seed")}

    # --- true weights: full + clean ---
    full = derive_table(W1, b1, W2, b2, clean_only=False)
    clean = derive_table(W1, b1, W2, b2, clean_only=True)
    res["full"] = {k: v for k, v in full.items() if k not in ("table", "covered")}
    res["full"]["table"] = full["table"].tolist()
    res["clean"] = {k: v for k, v in clean.items() if k not in ("table", "covered")}
    res["clean"]["table"] = clean["table"].tolist()
    res["clean"]["coverage_frac"] = float(clean["covered"].float().mean())
    print(f"full: units {full['n_units_used']} keyset median "
          f"{full['keyset_size_median']:.0f} mean {full['keyset_size_mean']:.1f} "
          f"max {full['keyset_size_max']}")
    print(f"clean: n_clean {clean['n_clean']} coverage "
          f"{res['clean']['coverage_frac']:.3f} singleton frac "
          f"{clean['keyset_size_frac_singleton']:.3f}")

    # --- null 1: shuffle values (permute W2 columns) ---
    g = torch.Generator().manual_seed(7)
    perm = torch.randperm(H, generator=g)
    W2s = W2[:, perm]
    shuf_full = derive_table(W1, b1, W2s, b2, clean_only=False)
    shuf_clean = derive_table(W1, b1, W2s, b2, clean_only=True)
    res["shuffle_values"] = {
        "full_table": shuf_full["table"].tolist(),
        "clean_table": shuf_clean["table"].tolist(),
        "clean_coverage_frac": float(shuf_clean["covered"].float().mean()),
        # keysets are unchanged by a value shuffle; values differ
        "full_table_differs_from_true": bool(
            (shuf_full["table"] != full["table"]).any().item()),
    }
    print("shuffle-values: full table differs from true:",
          res["shuffle_values"]["full_table_differs_from_true"])

    # --- null 2: random weights, matched shapes/stds ---
    W1r = random_like(W1, seed=3001)
    b1r = torch.zeros_like(b1)
    W2r = random_like(W2, seed=3002)
    b2r = torch.zeros_like(b2)
    rnd = derive_table(W1r, b1r, W2r, b2r, clean_only=True)
    rnd_full = derive_table(W1r, b1r, W2r, b2r, clean_only=False)
    res["random"] = {
        "n_clean": rnd["n_clean"],
        "clean_coverage_frac": float(rnd["covered"].float().mean()),
        "keyset_size_median": rnd["keyset_size_median"],
        "keyset_size_mean": rnd["keyset_size_mean"],
        "keyset_size_frac_singleton": rnd["keyset_size_frac_singleton"],
        "keyset_size_frac_gt_half": rnd["keyset_size_frac_gt_half"],
    }
    print(f"random: n_clean {rnd['n_clean']} coverage "
          f"{res['random']['clean_coverage_frac']:.3f} keyset median "
          f"{rnd['keyset_size_median']:.0f} singleton frac "
          f"{rnd['keyset_size_frac_singleton']:.3f}")

    res["wall_s"] = round(time.time() - t0, 1)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print("wrote", args.out, "wall", res["wall_s"], "s")

if __name__ == "__main__":
    main()
