"""Round 3, Idea 2 — Eat the lottery ticket (sparse subnetwork).

Cold-2 step 3 found the MLP dense (~90% of units needed). But that was
ablation of the FULL network. The lottery-ticket question is different:
does a SPARSE subnetwork of the grokked donor, pruned and retrained,
still reach 100% on the task with far fewer active units per input?
If so, eat the sparse network: with H' units the mask program is
H' x 33 coefficients, and the total program may beat the lookup.

Pre-commitment: structured unit pruning by importance
||W1[h]|| * ||W2[:,h]||. H' in [128, 64, 32, 16] descending, stop at the
first H' that fails to reach test >= 0.999 within 3000 fine-tune steps
(same recipe as grokking: AdamW lr 1e-3, wd 1.0, batch 512, the SAME
30% train split from the checkpoint). Controls: (a) pruned-only accuracy
(no retrain) at every H'; (b) random re-init of the smallest successful
H' retrained from scratch; (c) prune + retrain the shuffled donor at the
same H'. Extraction: from the smallest successful subnetwork, separable-
Fourier fits of its z_h + h1 fits, verified at 100% argmax vs the
subnetwork, with full size accounting vs the 12,769 lookup.
"""
import json, math, sys, time
import torch
import torch.nn.functional as F

torch.set_num_threads(2)
sys.path.insert(0, "/home/hatch/workspace/pi-eat-weights-novel-2")
sys.path.insert(0, "/home/hatch/workspace/pi-eat-weights-novel")
sys.path.insert(0, "/home/hatch/workspace/pi-eat-weights-cold")
sys.path.insert(0, "/home/hatch/workspace/pi-eat-weights-prototype")
from train_donor import TinyTransformer, all_pairs  # noqa: E402
from i1_sym import load_sd, fourier_design, fit_all, logits_from_z, SIG_FREQS, P  # noqa: E402
from j1_residual import staged_full  # noqa: E402

BASE = "/home/hatch/workspace/pi-eat-weights-prototype"
NOVEL2 = "/home/hatch/workspace/pi-eat-weights-novel-2"
N2 = "/home/hatch/workspace/pi-eat-weights-novel-2"


def build_from_sd(sd):
    m = TinyTransformer(sd.get("p", 113) if isinstance(sd, dict) else 113,
                        d=128, heads=4)
    return m


def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["state"]
    model = TinyTransformer(113, d=128, heads=4)
    model.load_state_dict({k: v.float() for k, v in sd.items()})
    return model, ck


def prune_mlp(model, keep_idx):
    """Replace the MLP with one keeping only units in keep_idx (LongTensor)."""
    import torch.nn as nn
    H = len(keep_idx)
    new0 = nn.Linear(128, H)
    new2 = nn.Linear(H, 128)
    with torch.no_grad():
        new0.weight.copy_(model.mlp[0].weight[keep_idx])
        new0.bias.copy_(model.mlp[0].bias[keep_idx])
        new2.weight.copy_(model.mlp[2].weight[:, keep_idx])
        new2.bias.copy_(model.mlp[2].bias)
    model.mlp = nn.Sequential(new0, nn.ReLU(), new2)
    return model


def acc_of(model, xy, y, idx):
    model.eval()
    with torch.no_grad():
        outs = []
        for i in range(0, len(idx), 4096):
            outs.append(model(xy(idx[i:i+4096])).argmax(-1))
        return (torch.cat(outs) == y[idx]).float().mean().item()


def finetune(model, xy, y, tr_idx, te_idx, steps=3000, eval_every=250):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1.0)
    best = 0.0
    for step in range(1, steps + 1):
        model.train()
        idx = tr_idx[torch.randint(0, len(tr_idx), (512,))]
        opt.zero_grad()
        loss = F.cross_entropy(model(xy(idx)), y[idx])
        loss.backward()
        opt.step()
        if step % eval_every == 0 or step == 1:
            te = acc_of(model, xy, y, te_idx)
            best = max(best, te)
            print(f"    step {step} loss {loss.item():.4f} test {te:.4f}", flush=True)
            if te >= 0.999:
                return step, te, best
    te = acc_of(model, xy, y, te_idx)
    return steps, te, max(best, te)


def main():
    t0 = time.time()
    a_all, b_all = all_pairs(113)
    y_all = (a_all + b_all) % 113
    model, ck = load_model(f"{BASE}/donor_grok.pt")
    tr_idx, te_idx = ck["train_idx"], ck["test_idx"]

    def xy(idx):
        return torch.stack([a_all[idx], b_all[idx],
                            torch.full_like(a_all[idx], 113)], dim=1)

    # importance: ||W1[h]|| * ||W2[:,h]||
    W1 = model.mlp[0].weight.detach()
    W2 = model.mlp[2].weight.detach()
    imp = W1.norm(dim=1) * W2.norm(dim=0)
    order = torch.argsort(imp, descending=True)

    out = {"pruned_only": {}, "retrain": {}, "wall_s": None}
    print("== pruned-only accuracy (no retrain) ==", flush=True)
    for H in (256, 128, 64, 32, 16):
        m2, _ = load_model(f"{BASE}/donor_grok.pt")
        prune_mlp(m2, order[:H])
        te = acc_of(m2, xy, y_all, te_idx)
        out["pruned_only"][str(H)] = te
        print(f"  H'={H}: pruned-only test {te:.4f}", flush=True)

    print("== prune + fine-tune, descending ==", flush=True)
    smallest_ok = None
    for H in (128, 64, 32, 16):
        m2, _ = load_model(f"{BASE}/donor_grok.pt")
        prune_mlp(m2, order[:H])
        print(f"  H'={H} fine-tuning...", flush=True)
        steps, te, best = finetune(m2, xy, y_all, tr_idx, te_idx)
        out["retrain"][str(H)] = {"steps": steps, "test": te, "best": best}
        print(f"  H'={H}: test {te:.4f} after {steps} steps", flush=True)
        if te >= 0.999:
            smallest_ok = (H, m2, order[:H])
            torch.save({"state": m2.state_dict(), "H": H, "test": te},
                       f"{N2}/donor_sparse_H{H}.pt")
        else:
            break
    if smallest_ok is None:
        print("No sparse subnetwork reached 0.999. Stopping Idea 2 here.", flush=True)
        out["wall_s"] = time.time() - t0
        json.dump(out, open(f"{N2}/j2_sparse.json", "w"), indent=1)
        return out

    H, sparse_model, keep = smallest_ok
    print(f"== controls at H'={H} ==", flush=True)
    # (b) random re-init, same architecture, retrain from scratch
    torch.manual_seed(1234)
    mrand = TinyTransformer(113, d=128, heads=4)
    prune_mlp(mrand, torch.arange(H))
    steps, te, best = finetune(mrand, xy, y_all, tr_idx, te_idx, steps=5500, eval_every=500)
    out["control_random_reinit"] = {"H": H, "steps": steps, "test": te, "best": best}
    print(f"  random re-init H'={H}: test {te:.4f} after {steps} steps", flush=True)
    # (c) shuffled donor pruned + retrained
    msh, _ = load_model(f"{BASE}/donor_shuffled.pt")
    W1s = msh.mlp[0].weight.detach(); W2s = msh.mlp[2].weight.detach()
    imps = W1s.norm(dim=1) * W2s.norm(dim=0)
    prune_mlp(msh, torch.argsort(imps, descending=True)[:H])
    steps, te, best = finetune(msh, xy, y_all, tr_idx, te_idx, steps=3000, eval_every=250)
    out["control_shuffled"] = {"H": H, "steps": steps, "test": te, "best": best}
    print(f"  shuffled donor pruned H'={H}: test {te:.4f} after {steps} steps", flush=True)

    # ---- extraction from the smallest successful subnetwork ----
    print(f"== extraction from H'={H} subnetwork ==", flush=True)
    sd = {k: v.double() for k, v in sparse_model.state_dict().items()}
    a, b = all_pairs(113)
    s = (a + b) % 113
    h1, Z, alpha, mu1, sig1 = staged_full(sd, a, b)
    exact_logits = logits_from_z(sd, h1, Z)
    # h1 fits: separable (33) and tensor-product (289) Fourier bases
    from j1_residual import fourier_cols
    Fa, Fb = fourier_cols(a, SIG_FREQS), fourier_cols(b, SIG_FREQS)
    Xsep = torch.cat([torch.ones(len(a), 1, dtype=torch.float64), Fa, Fb], dim=1)
    Xt = [torch.ones(len(a), 1, dtype=torch.float64), Fa, Fb]
    for j in range(16):
        Xt.append(Fa[:, j:j+1] * Fb)
    Xt = torch.cat(Xt, dim=1)
    _, _, r2h1_sep = fit_all(h1, Xsep)
    _, _, r2h1_ten = fit_all(h1, Xt)
    # z fits
    X = fourier_design(s, a, b, SIG_FREQS, "ab")
    coef, fit, r2z = fit_all(Z, X)
    fit_logits = logits_from_z(sd, h1, fit)
    am_z = (fit_logits.argmax(-1) == exact_logits.argmax(-1)).float().mean().item()
    # full program with fitted h1 (separable) + fitted z + exact downstream
    _, fit_h1, _ = fit_all(h1, Xsep)
    z_from_h1fit = fit_h1 @ sd["mlp.0.weight"].T + sd["mlp.0.bias"]
    lg2 = logits_from_z(sd, fit_h1, z_from_h1fit)
    am_full = (lg2.argmax(-1) == exact_logits.argmax(-1)).float().mean().item()
    # variant (a): fitted h1 + fitted z + exact W2/LN2/WU (no W1 needed)
    lg2a = logits_from_z(sd, fit_h1, fit)
    am_full_a = (lg2a.argmax(-1) == exact_logits.argmax(-1)).float().mean().item()
    # size accounting
    n_units = H
    exact_down = (128 * n_units + 128 + 113 * 128 + 113 + 256   # W2,b2,WU,bU,LN2
                  + 114 * 128 + 3 * 128 + 384 * 128 + 384 + 128 * 128 + 128 + 256  # attention path
                  + n_units * 128 + n_units)                    # W1,b1
    z_fit_consts = n_units * 33
    h1_fit_consts = 128 * 33
    out["extraction"] = {
        "H": H,
        "h1_separable_r2_median": r2h1_sep.median().item(),
        "h1_tensor_r2_median": r2h1_ten.median().item(),
        "z_r2_median": r2z.median().item(),
        "argmax_zfit_exact_h1": am_z,
        "argmax_fitted_h1_and_z": am_full,
        "argmax_fitted_h1_fitted_z": am_full_a,
        "consts_zfit_only": z_fit_consts,
        "consts_with_fitted_h1": z_fit_consts + h1_fit_consts,
        "consts_total_exact_downstream": z_fit_consts + exact_down,
        "consts_total_fitted_h1": z_fit_consts + h1_fit_consts + (
            128 * n_units + 128 + 113 * 128 + 113 + 256),
        "consts_total_fitted_h1_exact_W1": h1_fit_consts + (
            n_units * 128 + n_units) + (128 * n_units + 128 + 113 * 128 + 113 + 256),
        "lookup": 12769,
    }
    print(f"  h1 separable R2 med {r2h1_sep.median():.4f} tensor R2 med {r2h1_ten.median():.4f}", flush=True)
    print(f"  z R2 med {r2z.median():.4f} argmax(z-fit, exact h1) {am_z:.4f} "
          f"argmax(fitted h1+z) {am_full:.4f} argmax(fitted h1+fitted z) {am_full_a:.4f}", flush=True)
    print(f"  consts: z-fit {z_fit_consts} | +fitted h1 {z_fit_consts + h1_fit_consts} | "
          f"total exact downstream {z_fit_consts + exact_down} | "
          f"total fitted h1 {out['extraction']['consts_total_fitted_h1']}", flush=True)
    out["wall_s"] = time.time() - t0
    json.dump(out, open(f"{N2}/j2_sparse.json", "w"), indent=1)
    print(f"Idea 2 done in {out['wall_s']:.0f}s", flush=True)
    return out


if __name__ == "__main__":
    main()
