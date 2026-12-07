"""Idea 3 — Train donors to be eaten (edible architectures).

Architecture (discrete by construction): a 1-hidden-layer network on
one-hot(a) (+) one-hot(b) with SIGN activations trained by straight-through
estimator (STE):
    h = sign(W1 x + b1) in {+1,-1}^H,  logits = W2 h + b2.
By construction the computation IS a program: each hidden unit is a binary
threshold predicate, and because x is one-hot,
    W1[h] . x = u_h[a] + v_h[b],  u_h = W1[h,0:113], v_h = W1[h,113:226],
so each predicate is a separable threshold (u_h[a] + v_h[b] + b1[h] > 0).
Cold extraction reads W1, b1, W2, b2 from the checkpoint — no fitting is
needed for the program itself (it is exact by construction; the replication
check must pass or it is a bug). The eating question is whether the
per-token tables u_h, v_h and the output columns W2[:,h] are THEMSELVES
simple (Fourier in token index) — if so the program compresses below the
lookup; if they are arbitrary tables, the program is a faithful rewrite
whose constants exceed the lookup, and the report says so.

Two numbers, reported separately:
  (a) eatable? program verifies exactly (must, by construction) AND the
      Fourier-compressed program verifies at 100% held-out AND is shorter
      than the 12,769-entry lookup.
  (b) knowledgeable? test accuracy on held-out pairs (30% train split,
      same protocol as the grok donor) vs the ordinary donor's 100%.
If it is eatable but holds much less knowledge, that is the result — it
solves the wrong problem — and it is reported as such, not as a win.

Nulls: same architecture with random weights (tables must NOT be
Fourier-simple; the compressed program must NOT verify).
Pre-commitment: sign-STE, H=64, lr 1e-3, up to 20k steps, early stop at
test >= 0.999. One retry at H=128 / lr 3e-3 if the first run fails to reach
train 0.99. No further variants.
"""
import json, math, time
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)

P = 113
BASE = "/home/hatch/workspace/pi-eat-weights-prototype"
NOVEL = "/home/hatch/workspace/pi-eat-weights-novel"
SIG_FREQS = [5, 7, 11, 14, 21, 37, 38, 46]
ALL_FREQS = list(range(1, 57))


def all_pairs(p=P):
    a = torch.arange(p).repeat_interleave(p)
    b = torch.arange(p).repeat(p)
    return a, b


class SignSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.sign(x)
    @staticmethod
    def backward(ctx, g):
        return g  # straight-through


class BinaryDonor(nn.Module):
    def __init__(self, p=P, H=64):
        super().__init__()
        self.fc1 = nn.Linear(2 * p, H)
        self.fc2 = nn.Linear(H, p)
    def forward(self, ab):
        a1 = F.one_hot(ab[:, 0], P).double()
        b1 = F.one_hot(ab[:, 1], P).double()
        x = torch.cat([a1, b1], dim=1)
        h = SignSTE.apply(self.fc1(x))
        return self.fc2(h)


def acc(model, ab, y, chunk=4096):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(ab), chunk):
            preds.append(model(ab[i:i+chunk]).argmax(-1))
    return (torch.cat(preds) == y).float().mean().item()


def train(H=64, lr=1e-3, steps=20000, seed=0, tag="bin64"):
    torch.manual_seed(seed)
    t0 = time.time()
    a_all, b_all = all_pairs()
    y_all = (a_all + b_all) % P
    ab_all = torch.stack([a_all, b_all], dim=1)
    n = len(a_all)
    perm = torch.randperm(n)
    n_train = int(n * 0.30)
    tr_idx, te_idx = perm[:n_train], perm[n_train:]
    model = BinaryDonor(H=H).double()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)
    logf = open(f"{NOVEL}/i3_train_{tag}.log", "w")
    def log(m):
        print(m, flush=True); logf.write(m + "\n"); logf.flush()
    best_te = 0.0
    for step in range(1, steps + 1):
        model.train()
        idx = tr_idx[torch.randint(0, len(tr_idx), (512,))]
        opt.zero_grad()
        loss = F.cross_entropy(model(ab_all[idx]), y_all[idx])
        loss.backward()
        opt.step()
        if step % 500 == 0 or step == 1:
            tr = acc(model, ab_all[tr_idx], y_all[tr_idx])
            te = acc(model, ab_all[te_idx], y_all[te_idx])
            best_te = max(best_te, te)
            log(f"step {step} loss {loss.item():.4f} train {tr:.4f} test {te:.4f} "
                f"elapsed {time.time()-t0:.0f}s")
            if te >= 0.999:
                log(f"GROKKED test {te:.4f} at step {step}")
                break
    tr = acc(model, ab_all[tr_idx], y_all[tr_idx])
    te = acc(model, ab_all[te_idx], y_all[te_idx])
    log(f"FINAL train {tr:.4f} test {te:.4f} best_test {best_te:.4f} "
        f"steps {step} wall {time.time()-t0:.0f}s")
    torch.save({"state": model.state_dict(), "H": H, "lr": lr, "seed": seed,
                "train_acc": tr, "test_acc": te, "steps": step,
                "train_idx": tr_idx, "test_idx": te_idx},
               f"{NOVEL}/donor_{tag}.pt")
    return {"tag": tag, "H": H, "lr": lr, "train_acc": tr, "test_acc": te,
            "best_test": best_te, "steps": step, "wall_s": time.time() - t0}


def fourier_r2_table(T, freqs):
    """T: (H,113) per-token tables. Fit each row with Fourier basis in token
    index. Returns per-row R^2."""
    t = torch.arange(P, dtype=torch.float64)
    cols = [torch.ones(P, dtype=torch.float64)]
    for k in freqs:
        w = 2 * math.pi * k * t / P
        cols.append(torch.cos(w)); cols.append(torch.sin(w))
    X = torch.stack(cols, dim=1)  # (113, 1+2K)
    sol = torch.linalg.lstsq(X, T.T).solution  # (1+2K, H)
    fit = (X @ sol).T
    ss_res = ((T - fit) ** 2).sum(1)
    ss_tot = ((T - T.mean(1, keepdim=True)) ** 2).sum(1)
    return 1 - ss_res / ss_tot.clamp_min(1e-12), sol


def extract(tag):
    """Cold extraction from the checkpoint. The program is exact by
    construction; then test whether its TABLES are Fourier-simple, and
    whether the Fourier-compressed program verifies."""
    ck = torch.load(f"{NOVEL}/donor_{tag}.pt", map_location="cpu",
                    weights_only=False)
    sd = {k: v.double() for k, v in ck["state"].items()}
    H = ck["H"]
    W1, b1 = sd["fc1.weight"], sd["fc1.bias"]      # (H,226), (H,)
    W2, b2 = sd["fc2.weight"], sd["fc2.bias"]      # (113,H), (113,)
    U, V = W1[:, :P], W1[:, P:]                     # (H,113) each
    a_all, b_all = all_pairs()
    y_all = (a_all + b_all) % P
    ab_all = torch.stack([a_all, b_all], dim=1)
    model = BinaryDonor(H=H).double()
    model.load_state_dict(ck["state"]); model.eval()
    with torch.no_grad():
        pred_donor = torch.cat([model(ab_all[i:i+4096]).argmax(-1)
                                for i in range(0, len(ab_all), 4096)])
    # exact program from weights (replication check)
    h = torch.sign(U[:, a_all] + V[:, b_all] + b1[:, None])  # (H,N)
    logits_exact = W2 @ h + b2[:, None]
    rep = (logits_exact.argmax(0) == pred_donor).float().mean().item()
    # Fourier simplicity of the tables
    res = {"tag": tag, "H": H, "replication_vs_donor": rep,
           "donor_test_acc": ck["test_acc"]}
    for name, freqs in (("sig8", SIG_FREQS), ("all56", ALL_FREQS)):
        r2U, solU = fourier_r2_table(U, freqs)
        r2V, solV = fourier_r2_table(V, freqs)
        r2W, solW = fourier_r2_table(W2.T.contiguous(), freqs)  # (H,113): W2[:,h] vs c
        res[f"r2_U_{name}"] = {"median": r2U.median().item(),
                               "mean": r2U.mean().item(),
                               "frac_gt_0.99": (r2U > 0.99).float().mean().item()}
        res[f"r2_V_{name}"] = {"median": r2V.median().item(),
                               "mean": r2V.mean().item(),
                               "frac_gt_0.99": (r2V > 0.99).float().mean().item()}
        res[f"r2_W2_{name}"] = {"median": r2W.median().item(),
                                "mean": r2W.mean().item(),
                                "frac_gt_0.99": (r2W > 0.99).float().mean().item()}
        # compressed program: replace tables by their Fourier fits
        t = torch.arange(P, dtype=torch.float64)
        cols = [torch.ones(P, dtype=torch.float64)]
        for k in freqs:
            w = 2 * math.pi * k * t / P
            cols.append(torch.cos(w)); cols.append(torch.sin(w))
        X = torch.stack(cols, dim=1)
        Uf = (X @ solU).T; Vf = (X @ solV).T; W2f = X @ solW  # (H,113),(H,113),(113,H)
        hf = torch.sign(Uf[:, a_all] + Vf[:, b_all] + b1[:, None])
        logits_f = W2f @ hf + b2[:, None]
        m = (logits_f.argmax(0) == pred_donor).float().mean().item()
        res[f"compressed_argmax_vs_donor_{name}"] = m
        # size: compressed program constants = H*(1+2K)*2 (U,V fits) +
        # H*(1+2K) (W2 fits) + H (b1) + 113 (b2); full program constants =
        # H*226 + H + 113*H + 113. Lookup = 12769 entries.
        K = len(freqs)
        res[f"compressed_constants_{name}"] = H * (1 + 2 * K) * 3 + H + 113
        print(f"[{tag}] {name}: R2 U med {r2U.median():.4f} V med "
              f"{r2V.median():.4f} W2 med {r2W.median():.4f} | compressed "
              f"argmax {m:.4f} | constants {res[f'compressed_constants_{name}']}",
              flush=True)
    res["full_constants"] = H * 226 + H + 113 * H + 113
    res["lookup_entries"] = P * P
    json.dump(res, open(f"{NOVEL}/i3_{tag}.json", "w"), indent=1)
    print(f"[{tag}] replication {rep:.4f} test_acc {ck['test_acc']:.4f} "
          f"full constants {res['full_constants']} vs lookup 12769", flush=True)
    return res


def random_null(H=64, seed=1):
    torch.manual_seed(seed)
    model = BinaryDonor(H=H).double()
    torch.save({"state": model.state_dict(), "H": H, "lr": 0, "seed": seed,
                "train_acc": 0.0, "test_acc": 0.0, "steps": 0,
                "train_idx": torch.tensor([]), "test_idx": torch.tensor([])},
               f"{NOVEL}/donor_random_bin.pt")
    return extract("random_bin")


if __name__ == "__main__":
    r = train(H=64, lr=1e-3, tag="bin64")
    if r["train_acc"] < 0.99:
        print("bin64 did not reach train 0.99; retry H=128 lr=3e-3", flush=True)
        train(H=128, lr=3e-3, tag="bin128")
        extract("bin128")
    extract("bin64")
    random_null()
