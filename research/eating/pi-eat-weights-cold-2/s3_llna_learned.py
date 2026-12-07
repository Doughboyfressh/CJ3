"""Step 3a (continued) — LEARNED-scalar LLNA check (the paper's version).

Appendix F (Huang et al.): "For each receiving vertex, a scalar constant
is learned" — one scalar per LayerNorm, optimised by gradient descent
against the original model (KL divergence), the same way optimal-ablation
vectors are learned. The mean-sigma test in s3_llna.py is NOT the paper's
test: the mean (0.0358 for ln2) is 4x position 2's sigma (0.009), and only
position 2 matters for the output (final logits come from position 2; ln1
and ln2 at positions 0/1 never reach it). A learned scalar could instead
land near position 2's value.

This script optimises the two scalars (ln1, ln2) by gradient descent on
KL(true || linearised) over a 2,000-pair subset (warm: it uses the donor's
outputs as the target, exactly as the paper's pruning stage does), then
evaluates argmax match on ALL 12,769 pairs. If the learned scalar recovers
>90% match, LLNA holds in the paper's sense; if not, it fails.
"""
import json, math, time
import torch
import torch.nn.functional as F

torch.set_num_threads(2)
import sys
sys.path.insert(0, "/home/hatch/workspace/pi-eat-weights-cold-2")
sys.path.insert(0, "/home/hatch/workspace/pi-eat-weights-cold")
from s3_llna import staged_lin
from model import load_donor

P = 113
DONOR = "/home/hatch/workspace/pi-eat-weights-prototype/donor_grok.pt"


def main():
    t0 = time.time()
    ck = torch.load(DONOR, map_location="cpu")
    sd = {k: v.double() for k, v in ck["state"].items()}
    model, _ = load_donor(DONOR)
    a_all = torch.arange(P).repeat_interleave(P)
    b_all = torch.arange(P).repeat(P)
    n = len(a_all)
    # donor logits on a 2,000-pair fitting subset (warm target)
    g = torch.Generator().manual_seed(0)
    fit_idx = torch.randperm(n, generator=g)[:2000]
    a_fit, b_fit = a_all[fit_idx], b_all[fit_idx]
    x_fit = torch.stack([a_fit, b_fit, torch.full_like(a_fit, P)], dim=1)
    with torch.no_grad():
        L_true_fit = torch.cat(
            [model(x_fit[i:i + 1024]) for i in range(0, len(x_fit), 1024)]
        ).double()
    # optimise log-sigmas (positive by construction), init at the mean sigmas
    log_s1 = torch.tensor(math.log(0.05), dtype=torch.float64, requires_grad=True)
    log_s2 = torch.tensor(math.log(0.0358), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([log_s1, log_s2], lr=0.05)
    for step in range(300):
        opt.zero_grad()
        _, L_lin = staged_lin(sd, a_fit, b_fit,
                              torch.exp(log_s1), torch.exp(log_s2))
        loss = F.kl_div(F.log_softmax(L_lin, dim=-1),
                        F.softmax(L_true_fit, dim=-1),
                        reduction="batchmean")
        loss.backward()
        opt.step()
        if step % 50 == 0 or step == 299:
            with torch.no_grad():
                m = (L_lin.argmax(-1) == L_true_fit.argmax(-1)).float().mean().item()
            print(f"step {step} KL {loss.item():.4f} fit-subset match {m:.4f} "
                  f"sig1 {math.exp(log_s1.item()):.4f} sig2 {math.exp(log_s2.item()):.4f}")
    s1, s2 = math.exp(log_s1.item()), math.exp(log_s2.item())
    # evaluate on ALL pairs
    Ls = []
    for i in range(0, n, 4096):
        _, lg = staged_lin(sd, a_all[i:i + 4096], b_all[i:i + 4096], s1, s2)
        Ls.append(lg)
    L_lin_all = torch.cat(Ls)
    with torch.no_grad():
        L_true_all = torch.cat(
            [model(torch.stack([a_all[i:i + 4096], b_all[i:i + 4096],
                                torch.full_like(a_all[i:i + 4096], P)], dim=1))
             for i in range(0, n, 4096)]).double()
    match = (L_lin_all.argmax(-1) == L_true_all.argmax(-1)).float().mean().item()
    c1 = L_lin_all - L_lin_all.mean(-1, keepdim=True)
    c2 = L_true_all - L_true_all.mean(-1, keepdim=True)
    lc = ((c1 * c2).sum(-1) / (c1.norm(dim=-1) * c2.norm(dim=-1))).mean().item()
    print(f"LEARNED-scalar LLNA: sig1 {s1:.4f} sig2 {s2:.4f} "
          f"ALL-pairs argmax match {match:.4f} logit corr {lc:.4f} "
          f"(paper threshold 0.90, Pi bar 1.00)")
    with open("/home/hatch/workspace/pi-eat-weights-cold-2/s3_llna_learned.json", "w") as f:
        json.dump({"sig1": s1, "sig2": s2, "match_all": match,
                   "logit_corr": lc, "wall_s": round(time.time() - t0, 1)}, f, indent=2)

if __name__ == "__main__":
    main()
