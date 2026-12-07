"""Idea 1 — Symbolic execution: are the MLP mask predicates simple?

The donor is a 1-layer transformer on [a, b, '='] predicting (a+b)%113.
Its computation is piecewise linear: for each MLP unit h, the ReLU mask bit
is sign(z_h(a,b)) where z_h is the pre-activation at the '=' position.
Symbolic execution means running the donor on symbolic inputs (a, b as
variables) and collecting the path conditions sign(z_h(a,b)) as programs.

Hypothesis under test: each z_h(a,b) is (approximately) a low-frequency
Fourier function of s=(a+b)%113 (and/or of a, b separately), because the
weights already gave up 8 clean embedding frequencies (cold-1). If so, the
mask predicate is a small Fourier-threshold program, and the network's
decision structure compresses from 12,606 regions to 512 small predicates.

Boundary (stated honestly, same as cold-2 step 2): derivation uses ONLY
weight tensors + input indices. It evaluates weight-implied intermediate
quantities (h1, z_h) at the probe inputs, and fits Fourier coefficients by
least squares on z_h values. It NEVER uses the donor's outputs. The donor
model is run only in verify.py, afterwards, to compare argmax.
Fitting on z_h is not training on outputs: z_h is a weight-implied
quantity, and all 12,769 pairs are held out from the donor's answers.

Size metrics (both reported, no hiding):
  M1 logic/decisions: total predicate coefficients (512 units x (2K+1))
     vs the 12,606 regions (cold-2 step 2) — does the DECISION structure
     compress?
  M2 total constants: weights (as program constants) + coefficients vs the
     lookup table (12,769 entries). A program that uses the weights as
     constants has NOT replaced them; if M2 is bigger than the lookup,
     the program is a faithful rewrite, not an eating in the strict sense,
     and the report says so.

Nulls: same pipeline on donor_random.pt and donor_shuffled.pt. A verifying
program must NOT emerge there: Fourier R^2 and sign agreement must be at
chance, and the fitted program's argmax match vs the null donor must be low.
"""
import json, math, sys, time
import torch

torch.set_num_threads(2)
sys.path.insert(0, "/home/hatch/workspace/pi-eat-weights-cold")
sys.path.insert(0, "/home/hatch/workspace/pi-eat-weights-prototype")
from circuit import layernorm, reconstruct_logits  # noqa: E402

P = 113
BASE = "/home/hatch/workspace/pi-eat-weights-prototype"
NOVEL = "/home/hatch/workspace/pi-eat-weights-novel"
SIG_FREQS = [5, 7, 11, 14, 21, 37, 38, 46]  # cold-1: above random null
ALL_FREQS = list(range(1, 57))              # full s-only Fourier basis


def all_pairs(p=P):
    a = torch.arange(p).repeat_interleave(p)
    b = torch.arange(p).repeat(p)
    return a, b


def load_sd(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = {k: v.double() for k, v in ck["state"].items()}
    return sd


def staged_h1_z(sd, a, b, chunk=4096):
    """Weight-implied staged pass. Returns h1 at '=' (N,128) and MLP
    pre-activations z (N,512). Never runs the donor model."""
    d = 128
    h1s, zs = [], []
    Wqkv = sd["attn.in_proj_weight"]; bqkv = sd["attn.in_proj_bias"]
    Wq, Wk, Wv = Wqkv[0:128], Wqkv[128:256], Wqkv[256:384]
    bq, bk, bv = bqkv[0:128], bqkv[128:256], bqkv[256:384]
    Wo, bo = sd["attn.out_proj.weight"], sd["attn.out_proj.bias"]
    for i in range(0, len(a), chunk):
        aa, bb = a[i:i+chunk], b[i:i+chunk]
        eq = torch.full_like(aa, P)
        x = torch.stack([aa, bb, eq], dim=1)
        h0 = sd["tok.weight"][x] + sd["pos.weight"][torch.arange(3)]
        outs = []
        for h in range(4):
            sl = slice(h * 32, (h + 1) * 32)
            Q = h0 @ Wq[sl].T + bq[sl]
            K = h0 @ Wk[sl].T + bk[sl]
            V = h0 @ Wv[sl].T + bv[sl]
            S = Q @ K.transpose(-1, -2) / math.sqrt(32)
            outs.append(torch.softmax(S, dim=-1) @ V)
        O = torch.cat(outs, dim=-1)
        attn_out = O @ Wo.T + bo
        h1 = layernorm(h0 + attn_out, sd["ln1.weight"], sd["ln1.bias"])
        z = h1[:, -1, :] @ sd["mlp.0.weight"].T + sd["mlp.0.bias"]
        h1s.append(h1[:, -1, :]); zs.append(z)
    return torch.cat(h1s), torch.cat(zs)


def fourier_design(s, a, b, freqs, mode):
    """Design matrix over N pairs. mode: 's' | 'ab' | 'sab'."""
    cols = [torch.ones_like(s, dtype=torch.float64)]
    if mode in ("s", "sab"):
        for k in freqs:
            w = 2 * math.pi * k * s.double() / P
            cols.append(torch.cos(w)); cols.append(torch.sin(w))
    if mode in ("ab", "sab"):
        for k in freqs:
            wa = 2 * math.pi * k * a.double() / P
            wb = 2 * math.pi * k * b.double() / P
            cols.append(torch.cos(wa)); cols.append(torch.sin(wa))
            cols.append(torch.cos(wb)); cols.append(torch.sin(wb))
    return torch.stack(cols, dim=1)


def fit_all(Z, X):
    """Least squares per unit: Z (N,512) ~ X (N,m). Returns coef (m,512),
    fitted (N,512), R^2 per unit."""
    sol = torch.linalg.lstsq(X, Z).solution          # (m,512)
    fit = X @ sol
    ss_res = ((Z - fit) ** 2).sum(0)
    ss_tot = ((Z - Z.mean(0, keepdim=True)) ** 2).sum(0)
    r2 = 1 - ss_res / ss_tot.clamp_min(1e-12)
    return sol, fit, r2


def logits_from_z(sd, h1, z, chunk=4096):
    """Staged pass from h1 and (possibly fitted) MLP pre-activations z."""
    outs = []
    for i in range(0, len(h1), chunk):
        m = torch.relu(z[i:i+chunk])
        mlp_out = m @ sd["mlp.2.weight"].T + sd["mlp.2.bias"]
        h2 = layernorm(h1[i:i+chunk] + mlp_out, sd["ln2.weight"], sd["ln2.bias"])
        outs.append(h2 @ sd["out.weight"].T + sd["out.bias"])
    return torch.cat(outs)


def run(tag, donor_path):
    t0 = time.time()
    sd = load_sd(donor_path)
    a, b = all_pairs()
    s = (a + b) % P
    h1, Z = staged_h1_z(sd, a, b)
    # replication sanity: staged pass must reproduce reconstruct_logits
    rep = reconstruct_logits(sd, a, b, use_mlp=True)
    from_z = logits_from_z(sd, h1, Z)
    rep_match = (rep.argmax(-1) == from_z.argmax(-1)).float().mean().item()
    maxdiff = (rep - from_z).abs().max().item()
    sign = (Z > 0)
    active_frac = sign.double().mean().item()
    # baseline sign agreement: predicting the marginal majority sign per unit
    maj = (sign.double().mean(0) > 0.5)
    base_sign = ((sign == maj.unsqueeze(0)).double().mean(0)).mean().item()

    models = {
        "A_s8": ("s", SIG_FREQS),
        "B_s56": ("s", ALL_FREQS),
        "C_ab8": ("ab", SIG_FREQS),
        "D_sab8": ("sab", SIG_FREQS),
    }
    out = {"tag": tag, "replication_argmax": rep_match, "replication_maxdiff": maxdiff,
           "active_frac": active_frac, "baseline_sign_agreement": base_sign,
           "models": {}, "wall_s": None}
    for name, (mode, freqs) in models.items():
        X = fourier_design(s, a, b, freqs, mode)
        coef, fit, r2 = fit_all(Z, X)
        sign_agree = ((fit > 0) == sign).double().mean(0)  # per unit
        logits = logits_from_z(sd, h1, fit)        # argmax match vs the staged (exact-z) logits -- derivation-internal
        argmax_vs_exact = (logits.argmax(-1) == from_z.argmax(-1)).float().mean().item()
        out["models"][name] = {
            "mode": mode, "n_freqs": len(freqs), "n_params": X.shape[1],
            "r2_median": r2.median().item(), "r2_mean": r2.mean().item(),
            "r2_frac_gt_0.99": (r2 > 0.99).float().mean().item(),
            "r2_frac_gt_0.9": (r2 > 0.9).float().mean().item(),
            "sign_agree_median": sign_agree.median().item(),
            "sign_agree_mean": sign_agree.mean().item(),
            "sign_agree_frac_eq_1": (sign_agree == 1.0).float().mean().item(),
            "sign_agree_frac_gt_0.999": (sign_agree > 0.999).float().mean().item(),
            "argmax_vs_exact_z": argmax_vs_exact,
            "logic_nodes": int(512 * X.shape[1]),
            "_coef": coef,
        }
        print(f"[{tag}] {name}: R2 med {r2.median():.4f} mean {r2.mean():.4f} | "
              f"sign med {sign_agree.median():.4f} frac==1 {(sign_agree == 1.0).float().mean():.3f} | "
              f"argmax vs exact {argmax_vs_exact:.4f}", flush=True)
    out["wall_s"] = time.time() - t0
    torch.save({name: out["models"][name]["_coef"] for name in out["models"]},
               f"{NOVEL}/i1_{tag}_coef.pt")
    for m in out["models"].values():
        m.pop("_coef", None)
    with open(f"{NOVEL}/i1_{tag}.json", "w") as f:
        json.dump(out, f, indent=1)
    print(f"[{tag}] done in {out['wall_s']:.1f}s, replication argmax {rep_match:.4f} "
          f"maxdiff {maxdiff:.2e}, active frac {active_frac:.3f}, "
          f"baseline sign {base_sign:.4f}", flush=True)
    return out


if __name__ == "__main__":
    run("grok", f"{BASE}/donor_grok.pt")
    run("random", f"{BASE}/donor_random.pt")
    run("shuffled", f"{BASE}/donor_shuffled.pt")
