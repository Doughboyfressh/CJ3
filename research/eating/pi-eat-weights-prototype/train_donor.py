"""Train a tiny donor on modular addition (a+b) % P.

Architectures:
  transformer: 1-layer transformer, d_model configurable, sequence [a, b, '='],
               predicts (a+b)%P at the '=' position. (Nanda et al. grokking setup)
  mlp: 2-layer MLP on one-hot(a) concat one-hot(b), predicts (a+b)%P.

Usage:
  python3 train_donor.py --arch transformer --p 113 --train-frac 0.30 --wd 1.0 \
      --steps 20000 --batch 512 --out donor_grok.pt --log donor_grok.log
  python3 train_donor.py --arch transformer --timing --steps 20
"""
import argparse, json, math, os, random, time
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)

def all_pairs(p):
    a = torch.arange(p).repeat_interleave(p)
    b = torch.arange(p).repeat(p)
    return a, b

class TinyTransformer(nn.Module):
    def __init__(self, p, d=128, heads=4, mlp_mult=4):
        super().__init__()
        self.p = p
        self.tok = nn.Embedding(p + 1, d)   # tokens 0..p-1 values, p = '='
        self.pos = nn.Embedding(3, d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, mlp_mult * d), nn.ReLU(),
                                 nn.Linear(mlp_mult * d, d))
        self.out = nn.Linear(d, p)
    def forward(self, x):
        # x: (B,3) tokens [a, b, '=']
        h = self.tok(x) + self.pos(torch.arange(3, device=x.device))
        h = self.ln1(h + self.attn(h, h, h, need_weights=False)[0])
        h = self.ln2(h + self.mlp(h))
        return self.out(h[:, -1, :])  # logits at '=' position

class TinyMLP(nn.Module):
    def __init__(self, p, hidden=256):
        super().__init__()
        self.p = p
        self.net = nn.Sequential(nn.Linear(2 * p, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, p))
    def forward(self, ab):
        # ab: (B,2) long tensor of (a,b)
        a1 = F.one_hot(ab[:, 0], self.p).float()
        b1 = F.one_hot(ab[:, 1], self.p).float()
        return self.net(torch.cat([a1, b1], dim=1))

def make_xy(model_arch, a, b):
    if model_arch == "transformer":
        eq = torch.full_like(a, 113)  # '=' token id = p (placeholder, fixed below)
        return torch.stack([a, b, eq], dim=1)
    return torch.stack([a, b], dim=1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["transformer", "mlp"], default="transformer")
    ap.add_argument("--p", type=int, default=113)
    ap.add_argument("--train-frac", type=float, default=0.30)
    ap.add_argument("--wd", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--log", default=None)
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--stop-train-acc", type=float, default=None,
                    help="stop as soon as train acc >= this (memorisation control)")
    ap.add_argument("--eval-every", type=int, default=500)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    p = args.p
    a_all, b_all = all_pairs(p)
    y_all = (a_all + b_all) % p
    n = len(a_all)
    perm = torch.randperm(n)
    n_train = int(n * args.train_frac)
    tr_idx, te_idx = perm[:n_train], perm[n_train:]

    if args.arch == "transformer":
        model = TinyTransformer(p, d=args.d, heads=args.heads)
        # fix '=' token id to p
        def xy(idx):
            x = torch.stack([a_all[idx], b_all[idx],
                             torch.full_like(a_all[idx], p)], dim=1)
            return x
    else:
        model = TinyMLP(p, hidden=args.hidden)
        def xy(idx):
            return torch.stack([a_all[idx], b_all[idx]], dim=1)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    logf = open(args.log, "w") if args.log else None
    def log(msg):
        print(msg, flush=True)
        if logf:
            logf.write(msg + "\n"); logf.flush()

    def acc(idx):
        model.eval()
        with torch.no_grad():
            outs = []
            for i in range(0, len(idx), 4096):
                chunk = idx[i:i+4096]
                outs.append(model(xy(chunk)).argmax(-1))
            pred = torch.cat(outs)
        return (pred == y_all[idx]).float().mean().item()

    t0 = time.time()
    if args.timing:
        # time N steps of minibatch training
        for step in range(args.steps):
            idx = tr_idx[torch.randint(0, len(tr_idx), (args.batch,))]
            opt.zero_grad()
            loss = F.cross_entropy(model(xy(idx)), y_all[idx])
            loss.backward()
            opt.step()
            if step in (0, 4, 9, 19):
                log(f"step {step} loss {loss.item():.4f} elapsed {time.time()-t0:.1f}s")
        log(f"TIMING arch={args.arch} d={args.d} batch={args.batch}: "
            f"{args.steps} steps in {time.time()-t0:.1f}s "
            f"({(time.time()-t0)/args.steps*1000:.0f} ms/step)")
        return

    best_te = 0.0
    for step in range(1, args.steps + 1):
        model.train()
        idx = tr_idx[torch.randint(0, len(tr_idx), (args.batch,))]
        opt.zero_grad()
        loss = F.cross_entropy(model(xy(idx)), y_all[idx])
        loss.backward()
        opt.step()
        if step % args.eval_every == 0 or step == 1:
            tr = acc(tr_idx); te = acc(te_idx)
            best_te = max(best_te, te)
            log(f"step {step} loss {loss.item():.4f} train {tr:.4f} test {te:.4f} "
                f"elapsed {time.time()-t0:.0f}s")
            if args.stop_train_acc is not None and tr >= args.stop_train_acc:
                log(f"STOP: train acc {tr:.4f} >= {args.stop_train_acc} at step {step}")
                break
            if te >= 0.999:
                log(f"GROKKED: test acc {te:.4f} at step {step}")
                break
    tr = acc(tr_idx); te = acc(te_idx)
    log(f"FINAL train {tr:.4f} test {te:.4f} best_test {best_te:.4f} "
        f"steps {step} wall {time.time()-t0:.0f}s")
    if args.out:
        torch.save({"state": model.state_dict(), "arch": args.arch, "p": p,
                    "d": args.d, "heads": args.heads, "hidden": args.hidden,
                    "train_frac": args.train_frac, "wd": args.wd, "lr": args.lr,
                    "seed": args.seed, "train_acc": tr, "test_acc": te,
                    "steps": step, "train_idx": tr_idx, "test_idx": te_idx},
                   args.out)
        log(f"saved {args.out}")

if __name__ == "__main__":
    main()
