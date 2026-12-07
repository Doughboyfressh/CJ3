"""Round 3, Idea 1 — Close the residual 3% (second-order symbolic).

Round 3 (novel/) Idea 1 found the MLP mask predicates are approximately
separable Fourier functions of a and b (C_ab8: R^2 0.9696, argmax 0.9995 vs
the donor) but NOT functions of s (R^2 0.0001). The residual ~3% is
attention-weight variation + LayerNorm. This script asks: is the residual
itself simple?

Structure of the exact computation (from the weights, staged pass):
  x = c + sum_h [alpha_{h,0} u_h(a) + alpha_{h,1} v_h(b)]   (pre-LN1, '=' pos)
  z_h = (P_h + sum_h' [alpha_{h',0} Q_{h,h'}(a) + alpha_{h',1} R_{h,h'}(b)]) / sigma(a,b) + S_h
so the residual of the separable fit is, to first order, a sum of terms
(shared scalar of (a,b)) x (per-unit separable Fourier function):
  shared scalars: d_alpha (8: per head, pos 0/1, minus mean), d_inv_sigma (1)
  per-unit functions: Fourier in a or b (16 each).
The experiment:
  A. Reproduce C_ab8; rank analysis of the per-side coefficient matrices
     (512x16 each) — does the base fit factor down?
  B. SVD of the residual matrix R (12769x512): spectrum, effective rank.
     Fit the top left-singular factors against a shared dictionary
     [1, Fourier_a/b, d_alpha, d_inv_sigma, d_alpha x Fourier, d_inv_sigma x Fourier].
     Are the residual's shared factors simple?
  C. Compressibility of the downstream pieces (the size question):
     out.weight columns as Fourier functions of c; out.bias; tok.weight
     columns as Fourier functions of token; SVD rank of mlp.2.weight and
     attn.out_proj.weight; QK logits and V tables as Fourier functions of
     a/b; sigma1^2 and mu1 against a tensor-product Fourier basis.
  D. Assemble the best two-stage program (rank-r factored base + rank-k
     shared-factor correction, exact downstream) and verify argmax vs the
     donor on all 12,769 pairs; count total constants vs the 12,769 lookup.

Derivation uses ONLY weight tensors + input indices (weight-implied
intermediates h1, z, alpha, sigma). The donor's outputs are never used in
derivation; verification compares against the staged exact-z logits, whose
replication of the donor was 1.0000 (max logit diff 0.0) in round 3.
"""
import json, math, sys, time
import torch

torch.set_num_threads(2)
sys.path.insert(0, "/home/hatch/workspace/pi-eat-weights-novel")
sys.path.insert(0, "/home/hatch/workspace/pi-eat-weights-cold")
sys.path.insert(0, "/home/hatch/workspace/pi-eat-weights-prototype")
from i1_sym import load_sd, all_pairs, fourier_design, fit_all, logits_from_z, SIG_FREQS, P  # noqa: E402
from circuit import layernorm, reconstruct_logits  # noqa: E402

BASE = "/home/hatch/workspace/pi-eat-weights-prototype"
NOVEL2 = "/home/hatch/workspace/pi-eat-weights-novel-2"


def staged_full(sd, a, b, chunk=4096):
    """Weight-implied staged pass. Returns h1, z, alpha (N,4,3) at '=',
    mu1, sigma1, x_pre (pre-LN1 vector at '='). Never runs the donor model."""
    h1s, zs, alphas, mus, sigs = [], [], [], [], []
    Wqkv = sd["attn.in_proj_weight"]; bqkv = sd["attn.in_proj_bias"]
    Wq, Wk, Wv = Wqkv[0:128], Wqkv[128:256], Wqkv[256:384]
    bq, bk, bv = bqkv[0:128], bqkv[128:256], bqkv[256:384]
    Wo, bo = sd["attn.out_proj.weight"], sd["attn.out_proj.bias"]
    for i in range(0, len(a), chunk):
        aa, bb = a[i:i+chunk], b[i:i+chunk]
        eq = torch.full_like(aa, P)
        x = torch.stack([aa, bb, eq], dim=1)
        h0 = sd["tok.weight"][x] + sd["pos.weight"][torch.arange(3)]
        outs, al = [], []
        for h in range(4):
            sl = slice(h * 32, (h + 1) * 32)
            Q = h0 @ Wq[sl].T + bq[sl]
            K = h0 @ Wk[sl].T + bk[sl]
            V = h0 @ Wv[sl].T + bv[sl]
            S = Q @ K.transpose(-1, -2) / math.sqrt(32)
            A = torch.softmax(S, dim=-1)
            al.append(A[:, 2, :])          # '=' row: weights on (a, b, '=')
            outs.append(A @ V)
        O = torch.cat(outs, dim=-1)
        attn_out = O @ Wo.T + bo
        xpre = h0[:, -1, :] + attn_out[:, -1, :]
        mu = xpre.mean(-1)
        var = xpre.var(-1, unbiased=False)
        sig = torch.sqrt(var + 1e-5)
        h1 = layernorm(h0 + attn_out, sd["ln1.weight"], sd["ln1.bias"])
        z = h1[:, -1, :] @ sd["mlp.0.weight"].T + sd["mlp.0.bias"]
        h1s.append(h1[:, -1, :]); zs.append(z)
        alphas.append(torch.stack(al, dim=1))
        mus.append(mu); sigs.append(sig)
    return (torch.cat(h1s), torch.cat(zs), torch.cat(alphas),
            torch.cat(mus), torch.cat(sigs))


def fourier_cols(t, freqs):
    """cos/sin columns for token vector t (no constant). Returns (N, 2*len(freqs))."""
    cols = []
    for k in freqs:
        w = 2 * math.pi * k * t.double() / P
        cols.append(torch.cos(w)); cols.append(torch.sin(w))
    return torch.stack(cols, dim=1)


def svd_energy(S):
    e = (S ** 2)
    cum = torch.cumsum(e, 0) / e.sum()
    out = {}
    for q in (0.9, 0.99, 0.999, 0.9999):
        out[f"rank@{q}"] = int((cum < q).sum().item()) + 1
    return out


def run(tag, donor_path):
    t0 = time.time()
    sd = load_sd(donor_path)
    a, b = all_pairs()
    s = (a + b) % P
    h1, Z, alpha, mu1, sig1 = staged_full(sd, a, b)
    exact_logits = logits_from_z(sd, h1, Z)
    # reference: staged exact-z replication of the donor (round 3: 1.0000)
    rep = reconstruct_logits(sd, a, b, use_mlp=True)
    rep_match = (rep.argmax(-1) == exact_logits.argmax(-1)).float().mean().item()
    print(f"[{tag}] replication argmax {rep_match:.4f}", flush=True)

    # ---- A. C_ab8 fit + coefficient rank ----
    X = fourier_design(s, a, b, SIG_FREQS, "ab")     # (N,33): [1, Fa(16), Fb(16)]
    coef, fit, r2 = fit_all(Z, X)
    resid = Z - fit
    Ca, Cb = coef[1:17].T.contiguous(), coef[17:33].T.contiguous()  # (512,16) each
    Sa = torch.linalg.svdvals(Ca); Sb = torch.linalg.svdvals(Cb)
    out = {"tag": tag, "replication_argmax": rep_match,
           "c_ab8_r2_median": r2.median().item(),
           "coef_a_svals": [round(v, 3) for v in Sa.tolist()],
           "coef_a_energy": svd_energy(Sa),
           "coef_b_svals": [round(v, 3) for v in Sb.tolist()],
           "coef_b_energy": svd_energy(Sb)}
    print(f"[{tag}] C_ab8 R2 med {r2.median():.4f} | coef-a rank@99.9% "
          f"{out['coef_a_energy']['rank@0.999']} coef-b {out['coef_b_energy']['rank@0.999']}", flush=True)

    # low-rank factored base fits: reconstruct coef per side at rank r
    def factored_logits(r):
        cr = torch.zeros_like(coef)
        cr[0] = coef[0]
        for side, sl in (("a", slice(1, 17)), ("b", slice(17, 33))):
            C = coef[sl].T.contiguous()                       # (512,16)
            U, S, Vh = torch.linalg.svd(C, full_matrices=False)
            Cr = (U[:, :r] * S[:r]) @ Vh[:r]                  # (512,16)
            cr[sl] = Cr.T
        zf = X @ cr
        lg = logits_from_z(sd, h1, zf)
        return (lg.argmax(-1) == exact_logits.argmax(-1)).float().mean().item(), cr
    out["factored"] = {}
    for r in (4, 8, 12, 16):
        am, _ = factored_logits(r)
        # constants: per side 512*r + r*16, plus 512 consts
        consts = 2 * (512 * r + r * 16) + 512
        out["factored"][f"r{r}"] = {"argmax": am, "consts": consts}
        print(f"[{tag}] factored rank {r}: argmax {am:.4f} consts {consts}", flush=True)

    # ---- B. Residual SVD + shared-factor dictionary ----
    U, S, Vh = torch.linalg.svd(resid, full_matrices=False)
    out["resid_svals_top10"] = [round(v, 2) for v in S[:10].tolist()]
    out["resid_energy"] = svd_energy(S)
    out["resid_fro"] = float(torch.linalg.norm(resid).item())
    print(f"[{tag}] resid SVD top10 {out['resid_svals_top10']} energy {out['resid_energy']}", flush=True)

    Fa, Fb = fourier_cols(a, SIG_FREQS), fourier_cols(b, SIG_FREQS)   # (N,16) each
    dalpha = alpha[:, :, :2] - alpha[:, :, :2].mean(0, keepdim=True)  # (N,4,2)
    dalpha = dalpha.reshape(len(a), 8)
    dinv = (1.0 / sig1 - (1.0 / sig1).mean()).unsqueeze(1)             # (N,1)
    # dictionary: [1, Fa, Fb, dalpha, dinv, dalpha x Fa, dalpha x Fb, dinv x Fa, dinv x Fb]
    dcols = [torch.ones(len(a), 1, dtype=torch.float64), Fa, Fb, dalpha, dinv]
    for j in range(8):
        dcols.append(dalpha[:, j:j+1] * Fa)
        dcols.append(dalpha[:, j:j+1] * Fb)
    dcols.append(dinv * Fa); dcols.append(dinv * Fb)
    D = torch.cat(dcols, dim=1)                                       # (N, 1+16+16+8+1+128+128+16+16=330)
    k = 8
    Uk = U[:, :k]
    solD, fitD, r2D = fit_all(Uk, D)
    out["factor_dict_r2"] = [round(v, 4) for v in r2D.tolist()]
    # sparse version: top-8 dictionary terms per factor, refit
    sparse_r2 = []
    for j in range(k):
        top = torch.topk(solD[:, j].abs(), 8).indices
        Dj = D[:, top]
        _, _, r2j = fit_all(Uk[:, j:j+1], Dj)
        sparse_r2.append(round(r2j.item(), 4))
    out["factor_dict_r2_sparse8"] = sparse_r2
    print(f"[{tag}] top-{k} residual-factor dict R2: {out['factor_dict_r2']}", flush=True)
    print(f"[{tag}] sparse-8 R2: {sparse_r2}", flush=True)

    # correction program: residual ~ Uk @ (Vh[:k] * S[:k]) ; shared factors via dict
    # constants: per-unit k (512*k) + dict coefs (k*8 sparse) + shared-scalar costs
    # (QK logits 4 heads x (17+17+1) = 140; sigma^2 tensor-product fit 289 — measured below)
    # verify argmax with rank-r base + rank-k correction at a few (r,k)
    def corrected_logits(r, kk, sparse=True):
        cr = torch.zeros_like(coef)
        cr[0] = coef[0]
        for sl in (slice(1, 17), slice(17, 33)):
            C = coef[sl].T.contiguous()
            Uu, Ss, Vhh = torch.linalg.svd(C, full_matrices=False)
            cr[sl] = ((Uu[:, :r] * Ss[:r]) @ Vhh[:r]).T
        zf = X @ cr
        # correction: Uk factors rebuilt from dictionary (sparse fits), times per-unit coefs
        corr = torch.zeros_like(Z)
        for j in range(kk):
            if sparse:
                top = torch.topk(solD[:, j].abs(), 8).indices
                Dj = D[:, top]
                solj = torch.linalg.lstsq(Dj, Uk[:, j:j+1]).solution
                uj = (Dj @ solj).squeeze(1)
            else:
                uj = fitD[:, j]
            corr += uj.unsqueeze(1) * (Vh[j] * S[j]).unsqueeze(0)
        zc = zf + corr
        lg = logits_from_z(sd, h1, zc)
        return (lg.argmax(-1) == exact_logits.argmax(-1)).float().mean().item()
    out["corrected"] = {}
    for (r, kk) in ((8, 4), (8, 8), (12, 8), (16, 8)):
        am = corrected_logits(r, kk)
        base_consts = 2 * (512 * r + r * 16) + 512
        corr_consts = kk * 512 + kk * 8 + 140 + 289
        out["corrected"][f"r{r}_k{kk}"] = {"argmax": am,
                                           "consts_zlevel": base_consts + corr_consts}
        print(f"[{tag}] corrected r{r} k{kk}: argmax {am:.4f} z-level consts "
              f"{base_consts + corr_consts}", flush=True)

    # ---- C. Downstream / attention-path compressibility ----
    # out.weight columns as Fourier functions of c
    ctok = torch.arange(P)
    Xc = fourier_design(ctok, ctok, ctok, SIG_FREQS, "s")  # (113,17) s-only
    WU = sd["out.weight"]                                  # (113,128)
    _, _, r2WU = fit_all(WU, Xc)
    bu = sd["out.bias"].unsqueeze(1)
    _, _, r2bu = fit_all(bu, Xc)
    # tok.weight columns as Fourier functions of token (tokens 0..112)
    TOK = sd["tok.weight"][:P]                             # (113,128)
    _, _, r2TOK = fit_all(TOK, Xc)
    # SVD ranks of the big linear maps
    SW2 = torch.linalg.svdvals(sd["mlp.2.weight"].double())     # (128,512)
    SWo = torch.linalg.svdvals(sd["attn.out_proj.weight"].double())
    out["downstream"] = {
        "out_weight_fourier_r2_median": r2WU.median().item(),
        "out_weight_fourier_r2_frac_gt0.9": (r2WU > 0.9).float().mean().item(),
        "out_bias_fourier_r2": r2bu.item(),
        "tok_weight_fourier_r2_median": r2TOK.median().item(),
        "tok_weight_fourier_r2_frac_gt0.9": (r2TOK > 0.9).float().mean().item(),
        "mlp2_svals_top5": [round(v, 2) for v in SW2[:5].tolist()],
        "mlp2_energy": svd_energy(SW2),
        "outproj_svals_top5": [round(v, 2) for v in SWo[:5].tolist()],
        "outproj_energy": svd_energy(SWo),
    }
    print(f"[{tag}] out.weight Fourier R2 med {r2WU.median():.4f} | tok R2 med "
          f"{r2TOK.median():.4f} | mlp2 rank@99.9% {out['downstream']['mlp2_energy']['rank@0.999']}",
          flush=True)

    # QK logits and V tables as Fourier functions of a / b (per head)
    Wqkv = sd["attn.in_proj_weight"]; bqkv = sd["attn.in_proj_bias"]
    Wq, Wk, Wv = Wqkv[0:128], Wqkv[128:256], Wqkv[256:384]
    bq, bk, bv = bqkv[0:128], bqkv[128:256], bqkv[256:384]
    Xa = fourier_design(a, a, b, SIG_FREQS, "ab")[:, 1:17]   # a-only cols (N,16)
    Xb = fourier_design(a, a, b, SIG_FREQS, "ab")[:, 17:33]  # b-only cols (N,16)
    qk_r2, v_r2 = [], []
    for h in range(4):
        sl = slice(h * 32, (h + 1) * 32)
        eqv = sd["tok.weight"][P] + sd["pos.weight"][2]
        qeq = eqv @ Wq[sl].T + bq[sl]
        ka = (sd["tok.weight"][a] + sd["pos.weight"][0]) @ Wk[sl].T + bk[sl]
        kb = (sd["tok.weight"][b] + sd["pos.weight"][1]) @ Wk[sl].T + bk[sl]
        la = (ka @ qeq) / math.sqrt(32)     # (N,) function of a
        lb = (kb @ qeq) / math.sqrt(32)     # (N,) function of b
        _, _, r2la = fit_all(la.unsqueeze(1), torch.cat([torch.ones(len(a), 1, dtype=torch.float64), Xa], 1))
        _, _, r2lb = fit_all(lb.unsqueeze(1), torch.cat([torch.ones(len(a), 1, dtype=torch.float64), Xb], 1))
        qk_r2 += [r2la.item(), r2lb.item()]
        Va = (sd["tok.weight"][a] + sd["pos.weight"][0]) @ Wv[sl].T + bv[sl]  # (N,32)
        Vb = (sd["tok.weight"][b] + sd["pos.weight"][1]) @ Wv[sl].T + bv[sl]
        _, _, r2Va = fit_all(Va, torch.cat([torch.ones(len(a), 1, dtype=torch.float64), Xa], 1))
        _, _, r2Vb = fit_all(Vb, torch.cat([torch.ones(len(a), 1, dtype=torch.float64), Xb], 1))
        v_r2 += [r2Va.median().item(), r2Vb.median().item()]
    out["qk_fourier_r2"] = [round(v, 4) for v in qk_r2]
    out["v_fourier_r2_median"] = [round(v, 4) for v in v_r2]
    print(f"[{tag}] QK-logit Fourier R2 {out['qk_fourier_r2']} | V R2 med {out['v_fourier_r2_median']}", flush=True)

    # sigma1^2 and mu1 against tensor-product Fourier basis (separable + cross)
    Xt = [torch.ones(len(a), 1, dtype=torch.float64), Fa, Fb]
    for j in range(16):
        Xt.append(Fa[:, j:j+1] * Fb)
    Xt = torch.cat(Xt, dim=1)   # (N, 1+16+16+256=289)
    _, _, r2sig = fit_all((sig1 ** 2).unsqueeze(1), Xt)
    _, _, r2mu = fit_all(mu1.unsqueeze(1), Xt)
    out["sigma2_tensor_r2"] = r2sig.item()
    out["mu1_tensor_r2"] = r2mu.item()
    print(f"[{tag}] sigma^2 tensor-product R2 {r2sig.item():.4f} mu R2 {r2mu.item():.4f}", flush=True)

    # wrong-pair diagnostics for the plain C_ab8 program
    fit_logits = logits_from_z(sd, h1, fit)
    am_full = (fit_logits.argmax(-1) == exact_logits.argmax(-1)).float().mean().item()
    wrong = (fit_logits.argmax(-1) != exact_logits.argmax(-1))
    top2 = torch.topk(fit_logits, 2, dim=-1).values
    margin = (top2[:, 0] - top2[:, 1])
    out["c_ab8_argmax"] = am_full
    out["c_ab8_wrong_pairs"] = int(wrong.sum().item())
    out["wrong_pair_margins"] = [round(v, 3) for v in margin[wrong].tolist()]
    out["margin_lt"] = {f"{t}": int((margin < t).sum().item())
                        for t in (0.01, 0.05, 0.1, 0.5, 1.0)}
    print(f"[{tag}] C_ab8 argmax {am_full:.4f} wrong {wrong.sum().item()} pairs, "
          f"margins<0.1: {out['margin_lt']['0.1']}", flush=True)

    out["wall_s"] = time.time() - t0
    with open(f"{NOVEL2}/j1_{tag}.json", "w") as f:
        json.dump(out, f, indent=1)
    print(f"[{tag}] done in {out['wall_s']:.1f}s", flush=True)
    return out


if __name__ == "__main__":
    run("grok", f"{BASE}/donor_grok.pt")
    run("random", f"{BASE}/donor_random.pt")
    run("shuffled", f"{BASE}/donor_shuffled.pt")
