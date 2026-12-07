"""Step 2 — WARM verification only.

Loads the donor (or the transformed donor for nulls) and the weight-derived
linear models from s2_programs.json, and scores them. This is the only
script that runs a donor.

Comparisons (all against the donor's TRUE logits on all 12,769 pairs):
  * replication: weight-implied f(x) vs donor logits — argmax match must be
    100% (else the staged pass is wrong, a bug not a result).
  * amplitude profiles (diag.py's definition: group by s, average, h[d],
    DFT): true vs f_lin vs f_loc. Question: does the MEAN Jacobian predict
    near-uniform amplitudes (true) or a peak at 7 (OV)? Report per-frequency
    fracs for the 7 signal frequencies and the profile correlation.
  * logit correlations (diag.py's centred per-pair cosine): f_lin, f_loc
    vs true. Compare with T0 0.863 / true-amp 0.965 from cold-1.
  * argmax matches: f_lin, f_loc vs donor.
  * within-s variance (diag.py's definition, true = 0.22): true, f_lin,
    f_loc, and the residuals R = f - f_lin, R_jacvar = f_loc - f_lin,
    R_local = f - f_loc. Where does the residual live — Jacobian variation
    or local nonlinearity?

Nulls: --donor-transform shuffle-mlp builds the shuffled donor (same
permutation as s2.py) and checks the shuffled-weight-derived models track
it (vs shuffled donor) and NOT the true donor (specificity). --donor-transform
random builds a random-weight donor; the amplitude question is moot there
(no Fourier signal), reported as such.
"""
import argparse, json, math
import numpy as np
import torch

torch.set_num_threads(2)
import sys
sys.path.insert(0, "/home/hatch/workspace/pi-eat-weights-cold")
from model import load_donor

P = 113
DONOR = "/home/hatch/workspace/pi-eat-weights-prototype/donor_grok.pt"
SIG = [5, 7, 11, 21, 37, 38, 46]


def amp_profile(L):
    """diag.py's amplitude profile: L (N,113) float64 numpy. Returns
    (amp_frac array length 56, within_s_var)."""
    a = np.repeat(np.arange(P), P)
    b = np.tile(np.arange(P), P)
    s = (a + b) % P
    Ls = np.zeros((P, P))
    within = []
    for sv in range(P):
        m = s == sv
        Ls[sv] = L[m].mean(axis=0)
        within.append(L[m].var(axis=0).mean())
    h = np.zeros(P)
    for d in range(P):
        h[d] = np.mean([Ls[sv, (sv - d) % P] for sv in range(P)])
    Fh = np.fft.rfft(h)
    amp = np.abs(Fh[1:]) / P * 2
    tot = amp.sum()
    return amp / tot, float(np.mean(within)), float(np.abs(L).mean())


def logit_corr(L1, L2):
    c1 = L1 - L1.mean(axis=-1, keepdims=True)
    c2 = L2 - L2.mean(axis=-1, keepdims=True)
    return float(((c1 * c2).sum(-1) /
                  (np.linalg.norm(c1, axis=-1) * np.linalg.norm(c2, axis=-1))).mean())


def build_donor(transform):
    model, ck = load_donor(DONOR)
    if transform == "none":
        return model
    sd = {k: v.clone() for k, v in model.state_dict().items()}
    if transform == "shuffle-mlp":
        g = torch.Generator().manual_seed(7)
        perm = torch.randperm(sd["mlp.2.weight"].shape[1], generator=g)
        sd["mlp.2.weight"] = sd["mlp.2.weight"][:, perm]
    elif transform == "random":
        for k in list(sd.keys()):
            if sd[k].dim() >= 2:
                g = torch.Generator().manual_seed(13)
                sd[k] = torch.randn(sd[k].shape, generator=g,
                                    dtype=sd[k].dtype) * sd[k].std()
    model.load_state_dict(sd)
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--programs", default="/home/hatch/workspace/pi-eat-weights-cold-2/s2_programs.json")
    ap.add_argument("--donor-transform", default="none",
                    choices=["none", "shuffle-mlp", "random"])
    ap.add_argument("--out", default="/home/hatch/workspace/pi-eat-weights-cold-2/s2_verify.json")
    args = ap.parse_args()
    progs = json.load(open(args.programs))
    assert progs["transform"] == args.donor_transform, \
        "programs transform must match donor transform"
    model = build_donor(args.donor_transform)
    a = np.repeat(np.arange(P), P)
    b = np.tile(np.arange(P), P)
    x = torch.stack([torch.from_numpy(a), torch.from_numpy(b),
                     torch.full_like(torch.from_numpy(a), P)], dim=1)
    with torch.no_grad():
        L_true = torch.cat([model(x[i:i + 4096]) for i in range(0, len(x), 4096)]
                           ).numpy().astype(np.float64)
    F = np.array(progs["f_logits"])
    FLIN = np.array(progs["f_lin_logits"])
    FLOC = np.array(progs["f_loc_logits"])
    res = {"transform": args.donor_transform,
           "ln_jac_fd_max_err": progs["ln_jac_fd_max_err"],
           "mask_active_frac_mean": progs["mask_active_frac_mean"]}

    # replication: weight-implied f vs donor
    res["replication_argmax"] = float((F.argmax(-1) == L_true.argmax(-1)).mean())
    res["replication_max_logit_diff"] = float(np.abs(F - L_true).max())
    print(f"replication argmax {res['replication_argmax']:.4f} "
          f"max logit diff {res['replication_max_logit_diff']:.2e}")

    # amplitude profiles
    amp_t, within_t, scale_t = amp_profile(L_true)
    amp_lin, within_lin, _ = amp_profile(FLIN)
    amp_loc, within_loc, _ = amp_profile(FLOC)
    res["true_within_s_var"] = within_t
    res["f_lin_within_s_var"] = within_lin
    res["f_loc_within_s_var"] = within_loc
    res["true_amp_top_freq"] = int(np.argmax(amp_t)) + 1
    res["f_lin_amp_top_freq"] = int(np.argmax(amp_lin)) + 1
    res["f_loc_amp_top_freq"] = int(np.argmax(amp_loc)) + 1
    res["amp_profile_corr_lin"] = float(np.corrcoef(amp_t, amp_lin)[0, 1])
    res["amp_profile_corr_loc"] = float(np.corrcoef(amp_t, amp_loc)[0, 1])
    res["amp_fracs"] = {str(k): {"true": round(float(amp_t[k - 1]), 4),
                                 "f_lin": round(float(amp_lin[k - 1]), 4),
                                 "f_loc": round(float(amp_loc[k - 1]), 4)}
                        for k in SIG}
    print(f"within-s var: true {within_t:.3f} f_lin {within_lin:.3f} "
          f"f_loc {within_loc:.3f}")
    print(f"amp profile corr: f_lin {res['amp_profile_corr_lin']:.3f} "
          f"f_loc {res['amp_profile_corr_loc']:.3f}")
    print("amp fracs (true / f_lin / f_loc):",
          {k: (v["true"], v["f_lin"], v["f_loc"])
           for k, v in res["amp_fracs"].items()})

    # logit correlations and argmax matches
    res["logit_corr_f_lin"] = logit_corr(FLIN, L_true)
    res["logit_corr_f_loc"] = logit_corr(FLOC, L_true)
    res["logit_corr_f"] = logit_corr(F, L_true)
    res["argmax_f_lin"] = float((FLIN.argmax(-1) == L_true.argmax(-1)).mean())
    res["argmax_f_loc"] = float((FLOC.argmax(-1) == L_true.argmax(-1)).mean())
    print(f"logit corr: f_lin {res['logit_corr_f_lin']:.4f} "
          f"f_loc {res['logit_corr_f_loc']:.4f} f {res['logit_corr_f']:.4f} "
          f"(T0 was 0.863, true-amp 0.965)")
    print(f"argmax: f_lin {res['argmax_f_lin']:.4f} "
          f"f_loc {res['argmax_f_loc']:.4f}")

    # residual decomposition: R = f - f_lin = R_jacvar + R_local
    R = F - FLIN
    R_jacvar = FLOC - FLIN
    R_local = F - FLOC
    _, within_R, _ = amp_profile(R)
    _, within_Rj, _ = amp_profile(R_jacvar)
    _, within_Rl, _ = amp_profile(R_local)
    res["resid_within_s_var_total"] = within_R
    res["resid_within_s_var_jacvar"] = within_Rj
    res["resid_within_s_var_local"] = within_Rl
    res["resid_total_var"] = float(R.var())
    res["resid_jacvar_var"] = float(R_jacvar.var())
    res["resid_local_var"] = float(R_local.var())
    res["logit_total_var"] = float(L_true.var())
    print(f"residual within-s var: total {within_R:.3f} jacvar {within_Rj:.3f} "
          f"local {within_Rl:.3f} (true within-s var {within_t:.3f})")
    print(f"residual total var {res['resid_total_var']:.3f} "
          f"jacvar {res['resid_jacvar_var']:.3f} "
          f"local {res['resid_local_var']:.3f} "
          f"logit total var {res['logit_total_var']:.3f}")

    # specificity (only meaningful for transformed weights): compare the
    # transformed-weight-derived f_lin against the TRUE donor
    if args.donor_transform != "none":
        model_true, _ = load_donor(DONOR)
        with torch.no_grad():
            L_true2 = torch.cat(
                [model_true(x[i:i + 4096]) for i in range(0, len(x), 4096)]
            ).numpy().astype(np.float64)
        res["specificity_logit_corr_f_lin_vs_true_donor"] = logit_corr(FLIN, L_true2)
        res["specificity_argmax_f_lin_vs_true_donor"] = float(
            (FLIN.argmax(-1) == L_true2.argmax(-1)).mean())
        print(f"specificity: f_lin logit corr vs TRUE donor "
              f"{res['specificity_logit_corr_f_lin_vs_true_donor']:.4f}, "
              f"argmax {res['specificity_argmax_f_lin_vs_true_donor']:.4f}")

    res["wall_s"] = None
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print("wrote", args.out)

if __name__ == "__main__":
    main()
