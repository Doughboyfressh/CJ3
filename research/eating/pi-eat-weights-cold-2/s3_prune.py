"""Step 3b — CAUSAL ABLATION on the mod-113 donor (D-RASP Step 2, unit level).

Huang et al. Step 2 prunes program components by causal intervention: remove
a component, measure the behavioural match to the original model, keep the
prune iff the match is preserved. This script does the unit-level version
for the MLP (the paper's Stage 2 splits MLPs; unit ablation is the finest
grain) plus head-level ablation, all by exact verification against the
donor's predictions (warm: the donor's outputs are the match target, exactly
as in the paper's pruning objective).

Questions:
  1. Single-unit importance: how many of the 512 MLP units are individually
     essential (ablating one alone drops the match)?
  2. Greedy cumulative ablation: sort units least-important-first, ablate
     cumulatively — how many units can be removed while the match stays
     100% (Pi's bar) / >=90% (the paper's bar)? If the match collapses after
     removing a few percent, the computation graph is dense and no sparse
     sub-program exists; if most units can go, it is prunable.
  3. Head ablation: match with each attention head removed (which heads are
     essential? cold-1 found one frequency per head: 21/11/5/38).

Ablation = replacing a unit's (or head's) contribution by zero — the
"optimal ablation" of the paper would instead learn a replacement vector;
zero is the strictest (most damaging) ablation, so a unit that survives
zero-ablation is certainly prunable, and a match that survives zero-ablation
of many units is a strong result. If even zero-ablation fails early, the
graph is dense under the strictest test.
"""
import json, math, time
import torch

torch.set_num_threads(2)
import sys
sys.path.insert(0, "/home/hatch/workspace/pi-eat-weights-cold-2")
sys.path.insert(0, "/home/hatch/workspace/pi-eat-weights-cold")
from s2 import layernorm
from model import load_donor

P = 113
DONOR = "/home/hatch/workspace/pi-eat-weights-prototype/donor_grok.pt"


def staged_ablate(sd, a, b, ablate_units=None, ablate_heads=None):
    """Staged pass with ablation. ablate_units: bool (512,) — zero that
    unit's ReLU output. ablate_heads: bool (4,) — zero that head's output.
    Returns logits (N,113)."""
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
        o = torch.softmax(S, dim=-1) @ V
        if ablate_heads is not None and ablate_heads[h]:
            o = torch.zeros_like(o)
        outs.append(o)
    attn_out = torch.cat(outs, dim=-1) @ Wo.T + bo
    h1 = layernorm(h0 + attn_out, sd["ln1.weight"], sd["ln1.bias"])
    m = torch.relu(h1 @ sd["mlp.0.weight"].T + sd["mlp.0.bias"])
    if ablate_units is not None:
        m = m * (~ablate_units).double()
    mlp_out = m @ sd["mlp.2.weight"].T + sd["mlp.2.bias"]
    h2 = layernorm(h1 + mlp_out, sd["ln2.weight"], sd["ln2.bias"])
    return h2[:, -1, :] @ sd["out.weight"].T + sd["out.bias"]


def main():
    t0 = time.time()
    ck = torch.load(DONOR, map_location="cpu")
    sd = {k: v.double() for k, v in ck["state"].items()}
    model, _ = load_donor(DONOR)
    a_all = torch.arange(P).repeat_interleave(P)
    b_all = torch.arange(P).repeat(P)
    n = len(a_all)
    # probe subset for single-unit importance (2,000 pairs), full set for curves
    g = torch.Generator().manual_seed(0)
    sub_idx = torch.randperm(n, generator=g)[:2000]
    a_sub, b_sub = a_all[sub_idx], b_all[sub_idx]
    x_sub = torch.stack([a_sub, b_sub, torch.full_like(a_sub, P)], dim=1)
    with torch.no_grad():
        pred_sub = torch.cat([model(x_sub[i:i + 1024]) for i in range(0, len(x_sub), 1024)]).argmax(-1)
        pred_all = torch.cat(
            [model(torch.stack([a_all[i:i + 4096], b_all[i:i + 4096],
                                torch.full_like(a_all[i:i + 4096], P)], dim=1))
             for i in range(0, n, 4096)]).argmax(-1)
    res = {"donor": DONOR}

    # --- head ablation (full set) ---
    head_match = []
    for h in range(4):
        ah = torch.zeros(4, dtype=torch.bool); ah[h] = True
        Ls = []
        for i in range(0, n, 4096):
            Ls.append(staged_ablate(sd, a_all[i:i + 4096], b_all[i:i + 4096],
                                    ablate_heads=ah))
        m = (torch.cat(Ls).argmax(-1) == pred_all).float().mean().item()
        head_match.append(round(m, 4))
        print(f"ablate head {h}: match {m:.4f}")
    res["head_ablation_match"] = head_match
    # ablate all heads (attention-only is the MLP-less model; ablate MLP too?)
    ah_all = torch.ones(4, dtype=torch.bool)
    Ls = []
    for i in range(0, n, 4096):
        Ls.append(staged_ablate(sd, a_all[i:i + 4096], b_all[i:i + 4096],
                                ablate_heads=ah_all))
    res["no_attention_match"] = float(
        (torch.cat(Ls).argmax(-1) == pred_all).float().mean())
    print(f"ablate ALL heads: match {res['no_attention_match']:.4f}")

    # --- single-unit importance (subset) ---
    importance = []
    for h in range(512):
        au = torch.zeros(512, dtype=torch.bool); au[h] = True
        L = staged_ablate(sd, a_sub, b_sub, ablate_units=au)
        m = (L.argmax(-1) == pred_sub).float().mean().item()
        importance.append(1.0 - m)
    importance = torch.tensor(importance)
    res["single_unit"] = {
        "n_units": 512,
        "mean_drop": round(float(importance.mean()), 4),
        "max_drop": round(float(importance.max()), 4),
        "n_units_drop_gt_0.01": int((importance > 0.01).sum()),
        "n_units_drop_gt_0.10": int((importance > 0.10).sum()),
        "n_units_drop_eq_0": int((importance == 0).sum()),
        "median_drop": round(float(importance.median()), 4),
    }
    print("single-unit ablation (2,000-pair subset):", res["single_unit"])

    # --- greedy cumulative ablation, least-important first (full set) ---
    order = torch.argsort(importance)  # ascending: least important first
    curve = []
    for frac in [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]:
        k = int(frac * 512)
        au = torch.zeros(512, dtype=torch.bool)
        if k:
            au[order[:k]] = True
        Ls = []
        for i in range(0, n, 4096):
            Ls.append(staged_ablate(sd, a_all[i:i + 4096], b_all[i:i + 4096],
                                    ablate_units=au))
        m = (torch.cat(Ls).argmax(-1) == pred_all).float().mean().item()
        curve.append({"frac_removed": frac, "n_removed": k,
                      "units_kept": 512 - k, "match": round(m, 4)})
        print(f"greedy: removed {frac:.0%} ({k} units), kept {512-k}, match {m:.4f}")
    res["greedy_curve"] = curve
    res["wall_s"] = round(time.time() - t0, 1)
    with open("/home/hatch/workspace/pi-eat-weights-cold-2/s3_prune.json", "w") as f:
        json.dump(res, f, indent=2)
    print("wrote s3_prune.json wall", res["wall_s"], "s")

if __name__ == "__main__":
    main()
