"""Step 3a — LLNA check on the mod-113 donor (D-RASP Step 1 gate).

From Huang et al., arXiv:2602.08857 (ICML 2026): a GPT-2-style transformer
translates faithfully into a D-RASP program ONLY under the Linear LayerNorm
Assumption (LLNA) — the LayerNorm variance term is replaced by a learned
scalar constant. The paper's decompilability criterion: LLNA holds iff
linearizing LayerNorm preserves >90% behavioural match. On models where
LLNA fails, decompilation does not succeed (their computation graphs stay
dense). LLNA is the gate for D-RASP Step 1; pruning (Step 2) never starts
if it fails.

This script: weight-implied staged pass with LayerNorm LINEARIZED — the
per-token variance is replaced by a scalar constant sigma_c, fitted as the
MEAN sigma over all operating points (weight-implied, no donor outputs).
Two variants: (i) one scalar per LayerNorm (ln1, ln2); (ii) one scalar per
(position, LayerNorm) — 6 scalars. The paper learns the scalars by gradient
optimisation against the original model (warm); the mean is the cheapest
honest fit, and if the mean fit already fails, gradient optimisation can
only help marginally — reported as such. Saves the linearised logits;
s3_verify.py compares them to the donor.

If LLNA fails here, the mod-113 donor is not D-RASP-decompilable, full
stop — and the reason is measured, not asserted.
"""
import argparse, json, math, time
import torch

torch.set_num_threads(2)
import sys
sys.path.insert(0, "/home/hatch/workspace/pi-eat-weights-cold-2")
from s2 import layernorm

P = 113
DONOR = "/home/hatch/workspace/pi-eat-weights-prototype/donor_grok.pt"


def lin_ln(x, gamma, beta, sigma_c, eps=1e-5):
    """LayerNorm with the variance replaced by a fixed scalar sigma_c."""
    mu = x.mean(dim=-1, keepdim=True)
    return (x - mu) / sigma_c * gamma + beta


def staged_lin(sd, a, b, sig1, sig2):
    """Staged pass with linearized LayerNorms. sig1/sig2: scalar or
    (3,) per-position scalars for ln1/ln2. Returns (x, logits)."""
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
    s1 = sig1 if torch.is_tensor(sig1) else torch.tensor(sig1)
    s2 = sig2 if torch.is_tensor(sig2) else torch.tensor(sig2)
    # lin_ln broadcasts sigma_c over the last dim; per-position needs (1,3,1)
    if s1.dim() == 1:
        s1 = s1.view(1, 3, 1)
    if s2.dim() == 1:
        s2 = s2.view(1, 3, 1)
    h1 = lin_ln(h0 + attn_out, sd["ln1.weight"], sd["ln1.bias"], s1)
    m = torch.relu(h1 @ sd["mlp.0.weight"].T + sd["mlp.0.bias"])
    mlp_out = m @ sd["mlp.2.weight"].T + sd["mlp.2.bias"]
    h2 = lin_ln(h1 + mlp_out, sd["ln2.weight"], sd["ln2.bias"], s2)
    logits = h2[:, -1, :] @ sd["out.weight"].T + sd["out.bias"]
    return h1, logits


def sigma_stats(sd, a, b):
    """Mean per-token sigma at ln1/ln2 inputs, over all pairs (weight-implied).
    Returns (sig1 scalar, sig1 per-position (3,), sig2 scalar, sig2 per-pos)."""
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
    u1 = h0 + attn_out
    sig1_all = torch.sqrt(u1.var(dim=-1, unbiased=False) + 1e-5)
    h1 = layernorm(u1, sd["ln1.weight"], sd["ln1.bias"])
    m = torch.relu(h1 @ sd["mlp.0.weight"].T + sd["mlp.0.bias"])
    mlp_out = m @ sd["mlp.2.weight"].T + sd["mlp.2.bias"]
    u2 = h1 + mlp_out
    sig2_all = torch.sqrt(u2.var(dim=-1, unbiased=False) + 1e-5)
    return (float(sig1_all.mean()), sig1_all.mean(dim=0),
            float(sig2_all.mean()), sig2_all.mean(dim=0),
            float(sig1_all.std()), float(sig2_all.std()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/hatch/workspace/pi-eat-weights-cold-2/s3_llna.json")
    args = ap.parse_args()
    t0 = time.time()
    ck = torch.load(DONOR, map_location="cpu")
    sd = {k: v.double() for k, v in ck["state"].items()}
    a_all = torch.arange(P).repeat_interleave(P)
    b_all = torch.arange(P).repeat(P)
    n = len(a_all)

    # fit sigma constants (weight-implied; chunked)
    s1_list, s1p_list, s2_list, s2p_list, s1sd_list, s2sd_list = [], [], [], [], [], []
    for i in range(0, n, 4096):
        r = sigma_stats(sd, a_all[i:i + 4096], b_all[i:i + 4096])
        s1_list.append(r[0]); s1p_list.append(r[1]); s2_list.append(r[2])
        s2p_list.append(r[3]); s1sd_list.append(r[4]); s2sd_list.append(r[5])
    sig1 = float(sum(s1_list) / len(s1_list))
    sig1_pos = torch.stack(s1p_list).mean(dim=0)
    sig2 = float(sum(s2_list) / len(s2_list))
    sig2_pos = torch.stack(s2p_list).mean(dim=0)
    print(f"ln1 sigma mean {sig1:.4f} (std across pairs "
          f"{float(sum(s1sd_list)/len(s1sd_list)):.4f}) per-pos "
          f"{[round(v, 3) for v in sig1_pos.tolist()]}")
    print(f"ln2 sigma mean {sig2:.4f} (std across pairs "
          f"{float(sum(s2sd_list)/len(s2sd_list)):.4f}) per-pos "
          f"{[round(v, 3) for v in sig2_pos.tolist()]}")

    res = {"donor": DONOR, "sig1": sig1, "sig1_per_pos": sig1_pos.tolist(),
           "sig2": sig2, "sig2_per_pos": sig2_pos.tolist()}
    for name, s1, s2 in [("scalar", sig1, sig2),
                         ("per_position", sig1_pos, sig2_pos)]:
        Ls = []
        for i in range(0, n, 4096):
            _, lg = staged_lin(sd, a_all[i:i + 4096], b_all[i:i + 4096], s1, s2)
            Ls.append(lg)
        res[f"logits_{name}"] = torch.cat(Ls).tolist()
        print(f"variant {name}: computed linearised logits")
    res["wall_s"] = round(time.time() - t0, 1)
    with open(args.out, "w") as f:
        json.dump(res, f)
    print("wrote", args.out, "wall", res["wall_s"], "s")

if __name__ == "__main__":
    main()
