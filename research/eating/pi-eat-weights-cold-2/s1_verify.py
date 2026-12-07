"""Step 1 — WARM verification only.

Loads the donor model and the ground-truth permutation, and scores the
cold-extracted tables from s1_programs.json. This is the only script that
runs a donor or reads the permutation.

Checks:
  * donor vs pi: the donor must be 100% on the table it was trained on.
  * derived-full vs donor: REPLICATION — the rule rewrite must match the
    donor 100% by construction (else a bug in s1_cold.py).
  * clean-only vs donor: THE RESULT — coverage and accuracy of the discrete,
    readable subset. Abstain counts as wrong in the overall figure.
  * clean-unit votes: fraction of clean units whose value argmax equals
    pi(key) — do clean units vote correctly?
  * shuffled null: derived table from shuffled values must match the
    SHUFFLED donor (extraction tracks weights) and must NOT match the true
    donor (specificity). Clean table from true weights must NOT match the
    shuffled donor.
  * random null: extraction abstains (n_clean ~ 0) — reported from
    s1_programs.json, no donor to run.
"""
import argparse, json, time
import torch
import torch.nn as nn

torch.set_num_threads(2)

def load_donor(path):
    ck = torch.load(path, map_location="cpu")
    p, H = ck["p"], ck["hidden"]
    m = nn.Sequential(nn.Linear(p, H), nn.ReLU(), nn.Linear(H, p))
    m.load_state_dict(ck["state"])
    m.eval()
    return m, ck

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", default="/home/hatch/workspace/pi-eat-weights-cold-2/donor_perm_h256_wd1.pt")
    ap.add_argument("--programs", default="/home/hatch/workspace/pi-eat-weights-cold-2/s1_programs.json")
    ap.add_argument("--out", default="/home/hatch/workspace/pi-eat-weights-cold-2/s1_verify.json")
    args = ap.parse_args()
    t0 = time.time()
    donor, ck = load_donor(args.donor)
    pi = ck["perm"]                       # ground truth (p,)
    p, H = ck["p"], ck["hidden"]
    progs = json.load(open(args.programs))
    x = torch.eye(p)
    with torch.no_grad():
        pred = donor(x).argmax(-1)
    res = {"donor": args.donor, "p": p, "hidden": H}

    # donor correctness
    res["donor_vs_pi"] = float((pred == pi).float().mean())
    print(f"donor vs pi: {res['donor_vs_pi']:.4f}")

    # replication: full derived table vs donor
    full = torch.tensor(progs["full"]["table"])
    res["derived_full_vs_donor"] = float((full == pred).float().mean())
    print(f"derived-full vs donor (replication): {res['derived_full_vs_donor']:.4f}")

    # THE RESULT: clean-only table vs donor
    clean = torch.tensor(progs["clean"]["table"])
    covered = clean != -1
    res["clean_coverage_frac"] = float(covered.float().mean())
    res["clean_vs_donor_covered"] = float(
        (clean[covered] == pred[covered]).float().mean()) if covered.any() else None
    res["clean_vs_donor_overall"] = float(
        ((clean == pred) & covered).float().mean())
    res["clean_vs_pi_covered"] = float(
        (clean[covered] == pi[covered]).float().mean()) if covered.any() else None
    print(f"clean coverage {res['clean_coverage_frac']:.3f} "
          f"vs donor (covered) {res['clean_vs_donor_covered']} "
          f"overall {res['clean_vs_donor_overall']:.4f}")

    # clean-unit votes: does each clean unit's value argmax equal pi(key)?
    sd = ck["state"]
    W1 = sd["0.weight"].double(); b1 = sd["0.bias"].double()
    W2 = sd["2.weight"].double()
    K = (W1 + b1[:, None]) > 0
    ksizes = K.sum(dim=1)
    clean_idx = (ksizes == 1).nonzero(as_tuple=True)[0]
    votes_ok = 0
    for h in clean_idx.tolist():
        a = K[h].nonzero(as_tuple=True)[0].item()
        if int(W2[:, h].argmax()) == int(pi[a]):
            votes_ok += 1
    res["n_clean_units"] = len(clean_idx)
    res["clean_units_voting_correctly"] = (
        votes_ok / len(clean_idx) if len(clean_idx) else None)
    print(f"clean units {len(clean_idx)} voting correctly: "
          f"{res['clean_units_voting_correctly']}")

    # shuffled null: build the shuffled donor (same permutation as s1_cold.py)
    g = torch.Generator().manual_seed(7)
    perm = torch.randperm(H, generator=g)
    sd_shuf = {k: v.clone() for k, v in ck["state"].items()}
    sd_shuf["2.weight"] = sd_shuf["2.weight"][:, perm]
    m_shuf = nn.Sequential(nn.Linear(p, H), nn.ReLU(), nn.Linear(H, p))
    m_shuf.load_state_dict(sd_shuf); m_shuf.eval()
    with torch.no_grad():
        pred_shuf = m_shuf(x).argmax(-1)
    shuf_full = torch.tensor(progs["shuffle_values"]["full_table"])
    res["shuffled_derived_vs_shuffled_donor"] = float(
        (shuf_full == pred_shuf).float().mean())
    res["true_derived_vs_shuffled_donor"] = float(
        (full == pred_shuf).float().mean())
    res["shuffled_donor_vs_pi"] = float((pred_shuf == pi).float().mean())
    shuf_clean = torch.tensor(progs["shuffle_values"]["clean_table"])
    cov_s = shuf_clean != -1
    res["true_clean_vs_shuffled_donor_covered"] = float(
        (shuf_clean[cov_s] == pred_shuf[cov_s]).float().mean()) if cov_s.any() else None
    print(f"shuffled-derived vs shuffled donor: "
          f"{res['shuffled_derived_vs_shuffled_donor']:.4f} "
          f"(extraction tracks weights)")
    print(f"true-derived vs shuffled donor: {res['true_derived_vs_shuffled_donor']:.4f} "
          f"(specificity; must be low)")
    print(f"shuffled donor vs pi: {res['shuffled_donor_vs_pi']:.4f}")

    res["random_null"] = progs["random"]
    res["wall_s"] = round(time.time() - t0, 1)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print("wrote", args.out, "wall", res["wall_s"], "s")

if __name__ == "__main__":
    main()
