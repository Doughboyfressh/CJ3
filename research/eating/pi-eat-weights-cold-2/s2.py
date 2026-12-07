"""Step 2 — SECOND-ORDER analysis of the MLP on the mod-113 donor.

COLD RULE (auditable, with one stated grey zone): this script loads only
weight tensors and does tensor algebra on them (SVD/Fourier are not needed
here; the work is Jacobians of the weight-implied function). It never
instantiates the model, never calls model.forward(), and never uses the
donor's OUTPUTS (logits/predictions) anywhere in the derivation. The ONLY
script allowed to run the donor is s2_verify.py.

GREY ZONE, stated plainly: the analysis evaluates weight-implied
INTERMEDIATE quantities (attention outputs, MLP masks, Jacobians) at the
probe inputs (a,b) — the inputs are fixed indices, not donor outputs, and
every number is a deterministic function of the weight tensors. This is the
same boundary the first cold prototype drew in circuit.py (a forward pass
re-implemented as explicit tensor ops, used as a replication check). It is
weaker than Step 1's keyset analysis, which used no inputs at all. The
derivation uses no donor output; verification does.

Question (from cold-1's diagnosis): the OV circuit transmits frequency 7
dominantly, but the donor's TRUE logit amplitudes are near-uniform
(0.05-0.19) — the MLP equalises them — and the logits depend on (a,b)
beyond s=(a+b)%113 (within-s variance 0.22). Can second-order analysis read,
from the weights, HOW the MLP sets the amplitudes and produces the residual?

Method: let x = h1 at the '=' position (the MLP's input) and
  f(x) = Wout @ ln2(x + mlp(x)) + bout   (final logits, weight-implied).
The map is piecewise linear except for ln2. Its Jacobian at x is
  J(x) = Wout @ Dln2(u) @ (I + W2 diag(mask(x)) W1),
  u = x + mlp(x), mask = (x@W1.T + b1 > 0), Dln2 the LayerNorm Jacobian.
Two linear models around the mean operating point xbar = mean x(a,b):
  * mean-Jacobian model:  f_lin(x)  = f(xbar) + Jbar (x - xbar),
    Jbar = mean over pairs of J(x(a,b)).  This is the MLP's AVERAGE linear
    action. If its Fourier amplitudes are near-uniform (matching the true
    ones), the average map — not the nonlinearity — equalises the amplitudes.
  * local-Jacobian model: f_loc(x) = f(xbar) + J(xbar) (x - xbar).
Decomposition of the residual R = f(x) - f_lin(x):
  R = R_jacvar + R_local, with R_jacvar = (J(xbar) - Jbar)(x - xbar) (the
  Jacobian VARIES across pairs — different pairs use different linear maps)
  and R_local = f(x) - f_loc(x) (what even the best single linear model
  misses — mask flips + ln2 curvature). The variances of R, R_jacvar,
  R_local (within-s and total) say where the residual lives.

Outputs (saved to JSON): xbar, Jbar, J(xbar), f(xbar), per-pair f_lin,
f_loc, f(x) logits, and mask statistics. s2_verify.py compares these
against the donor's true logits (amplitudes, logit correlations, argmax
matches, within-s variances).

Nulls (weight-only transforms):
  * shuffle-mlp: permute W2 columns (break key-value pairings). The
    derived linear models must then track the SHUFFLED weights (match the
    shuffled donor) and NOT the true donor (specificity).
  * random: Gaussian matrices matched in shape/std. The donor's logits
    have no Fourier signal, so the amplitude question is moot; reported.
"""
import argparse, json, math, time
import torch

torch.set_num_threads(2)

P = 113
DONOR = "/home/hatch/workspace/pi-eat-weights-prototype/donor_grok.pt"
CHUNK = 256


def layernorm(x, gamma, beta, eps=1e-5):
    mu = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    return (x - mu) / torch.sqrt(var + eps) * gamma + beta


def layernorm_jac(u, gamma, eps=1e-5):
    """Jacobian of y = ((u-mu)/sigma)*gamma + beta, u: (..., d). Returns
    (..., d, d) with [i, j] = dy_i/du_j. Verified by finite differences in
    main() before any result is computed."""
    d = u.shape[-1]
    mu = u.mean(dim=-1, keepdim=True)
    var = u.var(dim=-1, keepdim=True, unbiased=False)
    sigma = torch.sqrt(var + eps)
    z = (u - mu) / sigma                      # (..., d)
    I = torch.eye(d, dtype=u.dtype)
    M = I - 1.0 / d - (z.unsqueeze(-1) * z.unsqueeze(-2)) / d
    # sigma is (...,1); gamma/sigma broadcasts to (...,d); the scale applies
    # per output row i: result[...,i,j] = (gamma[i]/sigma) * M[...,i,j].
    return (gamma / sigma).unsqueeze(-1) * M


def staged(sd, a, b):
    """Weight-implied forward pass as explicit tensor ops (cf. circuit.py).
    Returns (x, logits): x = h1 at '=' (MLP input, (N,128)), logits (N,113).
    Never calls model.forward()."""
    N = len(a)
    eq = torch.full_like(a, P)
    xx = torch.stack([a, b, eq], dim=1)
    h0 = sd["tok.weight"][xx] + sd["pos.weight"][torch.arange(3)]
    Wqkv = sd["attn.in_proj_weight"]; bqkv = sd["attn.in_proj_bias"]
    Wq, Wk, Wv = Wqkv[0:128], Wqkv[128:256], Wqkv[256:384]
    bq, bk, bv = bqkv[0:128], bqkv[128:256], bqkv[256:384]
    Wo, bo = sd["attn.out_proj.weight"], sd["attn.out_proj.bias"]
    outs = []
    for h in range(4):
        sl = slice(h * 32, (h + 1) * 32)
        Q = h0 @ Wq[sl].T + bq[sl]
        K = h0 @ Wk[sl].T + bk[sl]
        V = h0 @ Wv[sl].T + bv[sl]
        S = Q @ K.transpose(-1, -2) / math.sqrt(32)
        outs.append(torch.softmax(S, dim=-1) @ V)
    attn_out = torch.cat(outs, dim=-1) @ Wo.T + bo
    h1 = layernorm(h0 + attn_out, sd["ln1.weight"], sd["ln1.bias"])
    x = h1[:, -1, :]
    m = torch.relu(x @ sd["mlp.0.weight"].T + sd["mlp.0.bias"])
    mlp_out = m @ sd["mlp.2.weight"].T + sd["mlp.2.bias"]
    h2 = layernorm(h1[:, -1, :] + mlp_out, sd["ln2.weight"], sd["ln2.bias"])
    logits = h2 @ sd["out.weight"].T + sd["out.bias"]
    return x, logits


def mlp_and_jac(sd, x):
    """mlp(x), mask, and J_mlp = W2 diag(mask) W1 for a chunk. x: (N,128)."""
    W1 = sd["mlp.0.weight"]; b1 = sd["mlp.0.bias"]
    W2 = sd["mlp.2.weight"]; b2 = sd["mlp.2.bias"]
    pre = x @ W1.T + b1
    mask = pre > 0
    mlp_out = torch.relu(pre) @ W2.T + b2
    # J_mlp[c,i,j] = sum_h W2[i,h] * mask[c,h] * W1[h,j]
    A = W2.unsqueeze(0) * mask.unsqueeze(1).double()   # (N,128,512)
    Jm = torch.einsum("cih,hj->cij", A, W1)           # (N,128,128)
    return mlp_out, mask, Jm


def full_jac(sd, x):
    """J(x) = Wout @ Dln2(u) @ (I + J_mlp), u = x + mlp(x). x: (N,128)."""
    Wout = sd["out.weight"]
    mlp_out, mask, Jm = mlp_and_jac(sd, x)
    u = x + mlp_out
    D = layernorm_jac(u, sd["ln2.weight"])          # (N,128,128)
    I = torch.eye(x.shape[1], dtype=x.dtype)
    A = torch.matmul(D, I + Jm)                     # (N,128,128)
    J = torch.einsum("ij,cjk->cik", Wout, A)        # (N,113,128)
    return J, mlp_out, mask


def logits_from_x(sd, x):
    """Final logits from MLP input x (weight-implied tensor algebra only):
    f(x) = Wout @ ln2(x + mlp(x)) + bout. x: (N,128)."""
    mlp_out, _, _ = mlp_and_jac(sd, x)
    h2 = layernorm(x + mlp_out, sd["ln2.weight"], sd["ln2.bias"])
    return h2 @ sd["out.weight"].T + sd["out.bias"]


def apply_transform(sd, kind):
    import copy
    sd = {k: v.clone() for k, v in sd.items()}
    if kind == "none":
        return sd
    if kind == "shuffle-mlp":
        g = torch.Generator().manual_seed(7)
        perm = torch.randperm(sd["mlp.2.weight"].shape[1], generator=g)
        sd["mlp.2.weight"] = sd["mlp.2.weight"][:, perm]
        return sd
    if kind == "random":
        for k in list(sd.keys()):
            if sd[k].dim() >= 2:
                g = torch.Generator().manual_seed(13)
                sd[k] = torch.randn(sd[k].shape, generator=g,
                                    dtype=sd[k].dtype) * sd[k].std()
        return sd
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transform", default="none",
                    choices=["none", "shuffle-mlp", "random"])
    ap.add_argument("--out", default="/home/hatch/workspace/pi-eat-weights-cold-2/s2_programs.json")
    args = ap.parse_args()
    t0 = time.time()
    ck = torch.load(DONOR, map_location="cpu")
    sd = {k: v.double() for k, v in
          apply_transform(ck["state"], args.transform).items()}

    # --- unit test: LayerNorm Jacobian by finite differences ---
    g = torch.Generator().manual_seed(0)
    u_test = torch.randn(128, generator=g, dtype=torch.float64) * 2
    gamma = torch.randn(128, generator=g, dtype=torch.float64)
    beta = torch.randn(128, generator=g, dtype=torch.float64)
    J_analytic = layernorm_jac(u_test, gamma)
    eps_fd = 1e-6
    J_fd = torch.zeros(128, 128, dtype=torch.float64)
    for j in range(128):
        up = u_test.clone(); up[j] += eps_fd
        um = u_test.clone(); um[j] -= eps_fd
        J_fd[:, j] = (layernorm(up, gamma, beta) - layernorm(um, gamma, beta)) / (2 * eps_fd)
    fd_err = (J_analytic - J_fd).abs().max().item()
    print(f"LayerNorm Jacobian finite-difference max err: {fd_err:.2e}")
    assert fd_err < 1e-6, "LayerNorm Jacobian is wrong; aborting"

    a_all = torch.arange(P).repeat_interleave(P)
    b_all = torch.arange(P).repeat(P)
    n = len(a_all)

    # --- pass 1: all MLP inputs X, mean operating point xbar ---
    xs = []
    for i in range(0, n, 4096):
        x, _ = staged(sd, a_all[i:i + 4096], b_all[i:i + 4096])
        xs.append(x)
    X = torch.cat(xs)                            # (12769, 128)
    xbar = X.mean(dim=0)
    f_bar = logits_from_x(sd, xbar.unsqueeze(0))[0]
    J_xbar = full_jac(sd, xbar.unsqueeze(0))[0][0]   # (113, 128)

    # --- pass 2: mean Jacobian Jbar (accumulate only; no storage) ---
    Jbar_sum = torch.zeros(P, 128, dtype=torch.float64)
    mask_fracs = []
    for i in range(0, n, CHUNK):
        x_c = X[i:i + CHUNK]
        J_c, _, mask_c = full_jac(sd, x_c)
        Jbar_sum += J_c.sum(dim=0)
        mask_fracs.append(mask_c.double().mean().item())
    Jbar = Jbar_sum / n

    # --- pass 3: linearised logits (now that Jbar is finished) ---
    f_list, flin_list, floc_list = [], [], []
    for i in range(0, n, CHUNK):
        x_c = X[i:i + CHUNK]
        dx = x_c - xbar
        f_list.append(logits_from_x(sd, x_c))
        flin_list.append(f_bar + dx @ Jbar.T)
        floc_list.append(f_bar + dx @ J_xbar.T)
    F = torch.cat(f_list)                        # (12769, 113) weight-implied
    FLIN = torch.cat(flin_list)
    FLOC = torch.cat(floc_list)
    res = {
        "transform": args.transform,
        "donor": DONOR,
        "ln_jac_fd_max_err": fd_err,
        "n_pairs": n,
        "mask_active_frac_mean": float(sum(mask_fracs) / len(mask_fracs)),
        "xbar_norm": float(xbar.norm()),
        "Jbar_fro": float(Jbar.norm()),
        "J_xbar_fro": float(J_xbar.norm()),
        "Jbar_vs_Jxbar_rel_diff": float((Jbar - J_xbar).norm() / J_xbar.norm()),
        # save the linearised logits (small: 12769x113 float64 = 11.5 MB)
        "f_logits": F.tolist(),
        "f_lin_logits": FLIN.tolist(),
        "f_loc_logits": FLOC.tolist(),
        "wall_s": round(time.time() - t0, 1),
    }
    with open(args.out, "w") as f:
        json.dump(res, f)
    print(f"mask active frac mean: {res['mask_active_frac_mean']:.3f}")
    print(f"Jbar Fro {res['Jbar_fro']:.2f} J(xbar) Fro {res['J_xbar_fro']:.2f} "
          f"rel diff {res['Jbar_vs_Jxbar_rel_diff']:.3f}")
    print("wrote", args.out, "wall", res["wall_s"], "s")

if __name__ == "__main__":
    main()
