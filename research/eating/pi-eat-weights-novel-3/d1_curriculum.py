"""Direction 1 — Curriculum: teach the composition donor step by step.

Round 3 Idea 4 failed because no 2-layer composition donor grokked from
scratch (design A: test 0.0150 after 20,000 steps; design B: loss stuck at
chance). Here the curriculum does step 1 first, then step 2:

  Stage 1: 1-layer transformer, d=64, sequence [a, b, c, '='], target
           (a+b)%113. c is a uniform-random DISTRACTOR (the target does
           not depend on it), so the input distribution and the 4-row
           positional embedding already match stage 2 exactly.
  Stage 2: 2-layer transformer. Layer 1 is copied from the stage-1 donor
           and FROZEN (tok, pos, attn1, ln1, mlp1, ln2). Only layer 2
           (attn2, ln3, mlp2, ln4) and a fresh out head are trained, on
           f(a,b,c) = ((a+b)%113 + c)%113.
  Control: identical 2-layer model with a RANDOMLY initialised, frozen
           layer 1 — isolates "the grokked intermediate is what makes
           stage 2 learnable".
  Extraction (only if stage 2 groks): (a) decode the intermediate —
           ridge R^2 of Fourier features of s=(a+b)%113 against the frozen
           layer-1 hidden state at '='; (b) cold-extract from layer 2 —
           separable-Fourier mask fit of layer 2's MLP in (s, c), argmax
           vs the donor, full size accounting vs the 1,442,897-triple
           behaviour table.

Budget: stage 1 <= 15k steps, stage 2 <= 10k steps, control <= 5k steps,
early stop at test >= 0.999. d=64 throughout.
"""
import argparse, json, math, os, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)
P = 113

def all_pairs(p=P):
    a = torch.arange(p).repeat_interleave(p)
    b = torch.arange(p).repeat(p)
    return a, b

class OneLayer(nn.Module):
    """1-layer transformer on [a, b, c, '='] (4 positions)."""
    def __init__(self, p=P, d=64, heads=4):
        super().__init__()
        self.p, self.d = p, d
        self.tok = nn.Embedding(p + 1, d)
        self.pos = nn.Embedding(4, d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.ReLU(),
                                 nn.Linear(4 * d, d))
        self.out = nn.Linear(d, p)
    def forward(self, x):
        h = self.tok(x) + self.pos(torch.arange(4, device=x.device))
        h = self.ln1(h + self.attn(h, h, h, need_weights=False)[0])
        h = self.ln2(h + self.mlp(h))
        return self.out(h[:, -1, :])

class TwoLayer(nn.Module):
    """2-layer transformer on [a, b, c, '=']; layer 1 mirrors OneLayer."""
    def __init__(self, p=P, d=64, heads=4):
        super().__init__()
        self.p, self.d = p, d
        self.tok = nn.Embedding(p + 1, d)
        self.pos = nn.Embedding(4, d)
        self.attn1 = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        self.mlp1 = nn.Sequential(nn.Linear(d, 4 * d), nn.ReLU(),
                                  nn.Linear(4 * d, d))
        self.attn2 = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln3 = nn.LayerNorm(d)
        self.ln4 = nn.LayerNorm(d)
        self.mlp2 = nn.Sequential(nn.Linear(d, 4 * d), nn.ReLU(),
                                  nn.Linear(4 * d, d))
        self.out = nn.Linear(d, p)
    def layer1_out(self, x):
        """Hidden state at '=' after frozen layer 1 (pre-layer-2)."""
        h = self.tok(x) + self.pos(torch.arange(4, device=x.device))
        h = self.ln1(h + self.attn1(h, h, h, need_weights=False)[0])
        h = self.ln2(h + self.mlp1(h))
        return h
    def forward(self, x):
        h = self.layer1_out(x)
        h = self.ln3(h + self.attn2(h, h, h, need_weights=False)[0])
        h = self.ln4(h + self.mlp2(h))
        return self.out(h[:, -1, :])

def xy(a, b, c):
    return torch.stack([a, b, c, torch.full_like(a, P)], dim=1)

def train_stage1(d=64, steps=15000, seed=0, out=None, logf=None):
    torch.manual_seed(seed); random.seed(seed)
    a_all, b_all = all_pairs()
    n = len(a_all)
    perm = torch.randperm(n)
    tr_idx, te_idx = perm[:int(n * 0.30)], perm[int(n * 0.30):]
    model = OneLayer(d=d)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1.0)
    def acc(idx):
        model.eval()
        with torch.no_grad():
            # one random c per pair, fixed per call via generator
            g = torch.Generator().manual_seed(12345)
            c = torch.randint(0, P, (len(idx),), generator=g)
            preds = []
            for i in range(0, len(idx), 4096):
                ch = idx[i:i+4096]
                preds.append(model(xy(a_all[ch], b_all[ch], c[i:i+4096])).argmax(-1))
            pred = torch.cat(preds)
        return (pred == (a_all[idx] + b_all[idx]) % P).float().mean().item()
    t0 = time.time(); grokked_at = None
    for step in range(1, steps + 1):
        model.train()
        idx = tr_idx[torch.randint(0, len(tr_idx), (512,))]
        c = torch.randint(0, P, (512,))
        opt.zero_grad()
        loss = F.cross_entropy(model(xy(a_all[idx], b_all[idx], c)),
                               (a_all[idx] + b_all[idx]) % P)
        loss.backward(); opt.step()
        if step % 500 == 0 or step == 1:
            te = acc(te_idx)
            msg = f"[s1] step {step} loss {loss.item():.4f} test {te:.4f} {time.time()-t0:.0f}s"
            print(msg, flush=True)
            if logf: logf.write(msg + "\n"); logf.flush()
            if te >= 0.999:
                grokked_at = step; break
    te = acc(te_idx)
    print(f"[s1] FINAL test {te:.4f} steps {step} grokked_at {grokked_at} wall {time.time()-t0:.0f}s", flush=True)
    if out:
        torch.save({"state": model.state_dict(), "d": d, "test_acc": te,
                    "steps": step, "grok_step": grokked_at}, out)
    return model, te, grokked_at

def copy_layer1(two, one):
    # explicit copies (module names differ between the two classes)
    two.tok.weight.data.copy_(one.tok.weight.data)
    two.pos.weight.data.copy_(one.pos.weight.data)
    two.attn1.in_proj_weight.data.copy_(one.attn.in_proj_weight.data)
    two.attn1.in_proj_bias.data.copy_(one.attn.in_proj_bias.data)
    two.attn1.out_proj.weight.data.copy_(one.attn.out_proj.weight.data)
    two.attn1.out_proj.bias.data.copy_(one.attn.out_proj.bias.data)
    two.ln1.load_state_dict(one.ln1.state_dict())
    two.ln2.load_state_dict(one.ln2.state_dict())
    two.mlp1.load_state_dict(one.mlp.state_dict())

def train_stage2(two, n_train=30000, steps=10000, seed=1, logf=None, tag="s2"):
    torch.manual_seed(seed); random.seed(seed)
    # fixed train/test triple sets
    g = torch.Generator().manual_seed(999)
    a_tr = torch.randint(0, P, (n_train,), generator=g)
    b_tr = torch.randint(0, P, (n_train,), generator=g)
    c_tr = torch.randint(0, P, (n_train,), generator=g)
    y_tr = ((a_tr + b_tr) % P + c_tr) % P
    a_te = torch.randint(0, P, (20000,), generator=g)
    b_te = torch.randint(0, P, (20000,), generator=g)
    c_te = torch.randint(0, P, (20000,), generator=g)
    y_te = ((a_te + b_te) % P + c_te) % P
    # freeze layer 1 (tok, pos, attn1, ln1, mlp1, ln2)
    for mod in (two.tok, two.pos, two.attn1, two.ln1, two.mlp1, two.ln2):
        for p_ in mod.parameters():
            p_.requires_grad = False
    params = [p_ for p_ in two.parameters() if p_.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1.0)
    def acc(a, b, c, y):
        two.eval()
        with torch.no_grad():
            preds = []
            for i in range(0, len(a), 4096):
                preds.append(two(xy(a[i:i+4096], b[i:i+4096], c[i:i+4096])).argmax(-1))
            pred = torch.cat(preds)
        return (pred == y).float().mean().item()
    t0 = time.time(); grokked_at = None
    for step in range(1, steps + 1):
        two.train()
        idx = torch.randint(0, n_train, (512,))
        opt.zero_grad()
        loss = F.cross_entropy(two(xy(a_tr[idx], b_tr[idx], c_tr[idx])), y_tr[idx])
        loss.backward(); opt.step()
        if step % 500 == 0 or step == 1:
            te = acc(a_te, b_te, c_te, y_te)
            msg = f"[{tag}] step {step} loss {loss.item():.4f} test {te:.4f} {time.time()-t0:.0f}s"
            print(msg, flush=True)
            if logf: logf.write(msg + "\n"); logf.flush()
            if te >= 0.999:
                grokked_at = step; break
    te = acc(a_te, b_te, c_te, y_te)
    print(f"[{tag}] FINAL test {te:.4f} steps {step} grokked_at {grokked_at} wall {time.time()-t0:.0f}s", flush=True)
    return te, grokked_at

def decode_intermediate(two, n=20000, seed=7):
    """Ridge R^2 of Fourier features of s=(a+b)%113 against frozen layer-1
    hidden state at '='. Also decode c the same way (sanity: c should be
    decodable from the token embedding, s only if layer 1 computes it)."""
    g = torch.Generator().manual_seed(seed)
    a = torch.randint(0, P, (n,), generator=g)
    b = torch.randint(0, P, (n,), generator=g)
    c = torch.randint(0, P, (n,), generator=g)
    s = (a + b) % P
    two.eval()
    with torch.no_grad():
        hs = []
        for i in range(0, n, 4096):
            hs.append(two.layer1_out(xy(a[i:i+4096], b[i:i+4096], c[i:i+4096]))[:, -1, :])
        H = torch.cat(hs).numpy().astype(np.float64)
    def fourier(v, freqs=range(1, 57)):
        cols = [np.ones(len(v))]
        for k in freqs:
            cols.append(np.cos(2 * np.pi * k * v.numpy() / P))
            cols.append(np.sin(2 * np.pi * k * v.numpy() / P))
        return np.stack(cols, axis=1)
    def ridge_r2(X, Y, lam=1.0):
        # Y: (n, d) targets; return per-dim R^2, mean
        Xm = X.mean(0); Ym = Y.mean(0)
        Xc, Yc = X - Xm, Y - Ym
        A = Xc.T @ Xc + lam * np.eye(X.shape[1])
        W = np.linalg.solve(A, Xc.T @ Yc)
        pred = Xc @ W
        ss_res = ((Yc - pred) ** 2).sum(0)
        ss_tot = (Yc ** 2).sum(0)
        return float(np.mean(1 - ss_res / np.maximum(ss_tot, 1e-12)))
    out = {}
    for name, v in (("s", s), ("c", c), ("a", a), ("b", b)):
        F8 = fourier(v, range(1, 9))
        out[f"R2_{name}_fourier8"] = ridge_r2(F8, H)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--s1-steps", type=int, default=15000)
    ap.add_argument("--s2-steps", type=int, default=10000)
    ap.add_argument("--ctrl-steps", type=int, default=5000)
    ap.add_argument("--skip-s1", action="store_true")
    ap.add_argument("--s1-ckpt", default="donor_s1.pt")
    ap.add_argument("--out", default="d1.json")
    args = ap.parse_args()
    logf = open("d1_run.log", "w")
    res = {}
    if args.skip_s1:
        ck = torch.load(args.s1_ckpt)
        one = OneLayer(d=ck["d"])
        one.load_state_dict(ck["state"])
        res["s1"] = {"test_acc": ck["test_acc"], "steps": ck["steps"],
                     "grok_step": ck.get("grok_step"), "reused": True}
        print(f"[s1] reused {args.s1_ckpt}: test {ck['test_acc']:.4f}", flush=True)
    else:
        one, te1, g1 = train_stage1(d=args.d, steps=args.s1_steps, out=args.s1_ckpt, logf=logf)
        res["s1"] = {"test_acc": te1, "steps": args.s1_steps, "grok_step": g1}
    # stage 2 with the grokked layer 1
    two = TwoLayer(d=one.d)
    copy_layer1(two, one)
    te2, g2 = train_stage2(two, steps=args.s2_steps, logf=logf, tag="s2")
    res["s2"] = {"test_acc": te2, "grok_step": g2}
    torch.save({"state": two.state_dict(), "d": two.d, "test_acc": te2,
                "s2_grok_step": g2}, "donor_s2.pt")
    # control: random frozen layer 1
    two_r = TwoLayer(d=two.d)
    te_r, g_r = train_stage2(two_r, steps=args.ctrl_steps, seed=2, logf=logf, tag="ctrl-random-L1")
    res["control_random_L1"] = {"test_acc": te_r, "grok_step": g_r, "steps": args.ctrl_steps}
    # extraction, only if stage 2 grokked
    if g2 is not None:
        dec = decode_intermediate(two)
        res["decode_intermediate"] = dec
        print(f"[extract] decode: {dec}", flush=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2), flush=True)

if __name__ == "__main__":
    main()
