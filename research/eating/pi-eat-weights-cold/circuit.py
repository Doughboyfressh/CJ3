"""Circuit reconstruction of the grokked mod-113 donor, from weights only.

This module re-implements the donor's forward pass as explicit tensor ops on
the checkpoint's weight tensors -- no model instantiation, no model.forward()
call, and it never looks at the donor's predictions. It exists to test the
strongest non-vacuous cold translation: can the attention circuit alone
(reconstructed from weights, MLP ablated) reproduce the donor?

Two modes:
  use_mlp=True   full replication (sanity: must match the donor 100%).
                 If it does not, the circuit understanding (Q/K/V split, head
                 layout, LayerNorm placement) is wrong -- a bug, not a result.
  use_mlp=False  attention-only program: attention + LayerNorms + unembedding,
                 MLP ablated. This is the cold eat attempt at circuit level:
                 the program is built from weights (QK/OV circuits, norms),
                 and its correctness depends on the actual weight values.

MultiheadAttention layout (PyTorch): in_proj_weight rows [0:128]=Q,
[128:256]=K, [256:384]=V; per head 32 dims; out_proj mixes heads.
LayerNorm: (x-mean)/sqrt(var+eps)*gamma+beta, biased var, eps=1e-5.
"""
import math
import torch

P = 113


def layernorm(x, gamma, beta, eps=1e-5):
    mu = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    return (x - mu) / torch.sqrt(var + eps) * gamma + beta


def reconstruct_logits(sd, a, b, use_mlp=True):
    """sd: state dict (float64 tensors). a, b: LongTensor (N,). Returns logits (N,113)."""
    d = sd["tok.weight"].dtype
    N = len(a)
    eq = torch.full_like(a, P)
    x = torch.stack([a, b, eq], dim=1)                       # (N,3)
    h0 = sd["tok.weight"][x] + sd["pos.weight"][torch.arange(3)]  # (N,3,128)
    Wqkv = sd["attn.in_proj_weight"]
    bqkv = sd["attn.in_proj_bias"]
    Wq, Wk, Wv = Wqkv[0:128], Wqkv[128:256], Wqkv[256:384]
    bq, bk, bv = bqkv[0:128], bqkv[128:256], bqkv[256:384]
    Wo, bo = sd["attn.out_proj.weight"], sd["attn.out_proj.bias"]
    heads, hd = 4, 32
    outs = []
    for h in range(heads):
        sl = slice(h * hd, (h + 1) * hd)
        Q = h0 @ Wq[sl].T + bq[sl]                            # (N,3,32)
        K = h0 @ Wk[sl].T + bk[sl]
        V = h0 @ Wv[sl].T + bv[sl]
        S = Q @ K.transpose(-1, -2) / math.sqrt(hd)           # (N,3,3)
        A = torch.softmax(S, dim=-1)
        outs.append(A @ V)                                    # (N,3,32)
    O = torch.cat(outs, dim=-1)                               # (N,3,128)
    attn_out = O @ Wo.T + bo
    h1 = layernorm(h0 + attn_out, sd["ln1.weight"], sd["ln1.bias"])
    if use_mlp:
        m = torch.relu(h1 @ sd["mlp.0.weight"].T + sd["mlp.0.bias"])
        mlp_out = m @ sd["mlp.2.weight"].T + sd["mlp.2.bias"]
    else:
        mlp_out = torch.zeros_like(h1)
    h2 = layernorm(h1 + mlp_out, sd["ln2.weight"], sd["ln2.bias"])
    return h2[:, -1, :] @ sd["out.weight"].T + sd["out.bias"]
