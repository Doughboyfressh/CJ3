"""Step 3c — train a tiny transformer on Unique Copy (Huang et al.'s setting).

Task (Huang et al., arXiv:2602.08857, App. J.11): BOS x1..xn SEP x1..xn EOS,
tokens unique (sampled without replacement from 0..149). The model predicts
the next token (autoregressive). Training lengths <= 50 (uniform); testing
lengths [51,100] and [101,150]. Their model: 2 layers, 1 head, d=64,
lr 1e-3, dropout 0.1 — train 100.0 / [51,100] 100.0 / [101,150] 99.1,
length-generalised, decompiled (6-line program, Figure 3).

This script reproduces that setup as closely as the paper describes it:
a GPT-style model (causal attention, learned absolute positional
embeddings, 2 layers, 1 head, d=64, dropout 0.1, AdamW lr 1e-3), trained
by next-token prediction on the whole sequence. Bounded attempt: wall cap
12 minutes, eval every 500 steps on the three length bins (per-token
accuracy on the copy part AND exact-match sequence accuracy).
Length-generalisation = exact-match >= 90% on [101,150] (the paper's bar).

If it length-generalises, the door to D-RASP Step 1+2 on this donor opens
(LLNA check + component pruning). If it does not, the chain stops with the
measured numbers and the diagnosis.
"""
import argparse, math, random, time
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)

BOS, SEP, EOS, PAD = 150, 151, 152, 153
VOCAB = 154
MAXLEN = 304  # sequences are BOS + n + SEP + n + EOS = 2n+3 <= 303 for n=150


class Block(nn.Module):
    def __init__(self, d, heads, drop):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, heads, dropout=drop,
                                          batch_first=True)
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.ReLU(),
                                 nn.Linear(4 * d, d))
        self.drop = nn.Dropout(drop)

    def forward(self, h, mask):
        a = self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        h = self.ln1(h + self.drop(a))
        h = self.ln2(h + self.drop(self.mlp(h)))
        return h


class CopyGPT(nn.Module):
    def __init__(self, d=64, layers=2, heads=1, drop=0.1):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, d)
        self.pos = nn.Embedding(MAXLEN, d)
        self.blocks = nn.ModuleList([Block(d, heads, drop) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, VOCAB)

    def forward(self, x):
        B, T = x.shape
        h = self.tok(x) + self.pos(torch.arange(T, device=x.device))
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool,
                                     device=x.device), diagonal=1)
        for blk in self.blocks:
            h = blk(h, mask)
        return self.out(self.ln(h))


def make_batch(rng, L, batch):
    """Batch of `batch` unique-copy sequences of length L (copy part).
    Returns (x, y): x = BOS seq SEP seq EOS, y = x shifted (next-token)."""
    xs = []
    for _ in range(batch):
        toks = rng.sample(range(150), L)
        seq = [BOS] + toks + [SEP] + toks + [EOS]
        xs.append(seq)
    x = torch.tensor(xs, dtype=torch.long)
    y = torch.full_like(x, -100)
    y[:, :-1] = x[:, 1:]
    return x, y


@torch.no_grad()
def evaluate(model, rng, Lmin, Lmax, n_seq=64):
    """Per-token accuracy on the copy part + exact-match sequence accuracy.
    Copy part = positions after SEP (the second copy of the sequence)."""
    model.eval()
    tok_ok, tok_tot, seq_ok = 0, 0, 0
    for _ in range(n_seq):
        L = rng.randint(Lmin, Lmax)
        x, _ = make_batch(rng, L, 1)
        logits = model(x)
        pred = logits[0].argmax(-1)
        # copy part occupies positions len(BOS+seq+SEP)=L+2 .. 2L+1 (0-indexed:
        # x = [BOS, s1..sL, SEP, s1..sL, EOS]; predictions at positions
        # L+1 .. 2L predict s1..sL; position 2L+1 predicts EOS)
        cp = pred[L + 1: 2 * L + 1]          # predictions of the copied tokens
        tgt = x[0, L + 2: 2 * L + 2]          # the copied tokens themselves
        tok_ok += int((cp == tgt).sum())
        tok_tot += len(tgt)
        seq_ok += int(bool((cp == tgt).all()))
    model.train()
    return tok_ok / tok_tot, seq_ok / n_seq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=1)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--loss-mask", choices=["all", "copy"], default="all",
                    help="all: CE on every next-token position (paper-agnostic "
                    "default). copy: CE only on the predictable positions "
                    "(the copied tokens + EOS). The first copy is random "
                    "tokens, so its loss is irreducible (~ln 150) and its "
                    "gradient is pure noise drowning the copy signal.")
    ap.add_argument("--wall-cap-s", type=int, default=720)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="/home/hatch/workspace/pi-eat-weights-cold-2/donor_copy.pt")
    ap.add_argument("--log", default="/home/hatch/workspace/pi-eat-weights-cold-2/s3_train_copy.log")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    model = CopyGPT(d=args.d, layers=args.layers, heads=args.heads, drop=args.drop)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    logf = open(args.log, "w")
    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n"); logf.flush()
    t0 = time.time()
    best_long = 0.0
    for step in range(1, args.steps + 1):
        L = rng.randint(1, 50)
        x, y = make_batch(rng, L, args.batch)
        opt.zero_grad()
        if args.loss_mask == "copy":
            # Loss only on predictable targets: y[:, k] is the target
            # predicted by logits at position k; the target token at
            # sequence position j is predictable iff j in [L+2, 2L+2],
            # i.e. k = j-1 in [L+1, 2L+1]. The first copy's targets
            # (j in [1, L+1]) are random tokens whose loss is irreducible
            # noise (~ln 150 per position) drowning the copy signal.
            y2 = torch.full_like(y, -100)
            y2[:, L + 1: 2 * L + 2] = y[:, L + 1: 2 * L + 2]
            loss = F.cross_entropy(model(x).reshape(-1, VOCAB),
                                   y2.reshape(-1), ignore_index=-100)
        else:
            loss = F.cross_entropy(model(x).reshape(-1, VOCAB), y.reshape(-1),
                                   ignore_index=-100)
        loss.backward()
        opt.step()
        if step % args.eval_every == 0 or step == 1:
            r = {}
            for name, (lo, hi) in [("train<=50", (1, 50)), ("mid51-100", (51, 100)),
                                   ("long101-150", (101, 150))]:
                ta, sa = evaluate(model, rng, lo, hi, n_seq=32)
                r[name] = (ta, sa)
            best_long = max(best_long, r["long101-150"][1])
            log(f"step {step} loss {loss.item():.4f} elapsed {time.time()-t0:.0f}s | " +
                " | ".join(f"{k}: tok {v[0]:.3f} seq {v[1]:.3f}"
                           for k, v in r.items()))
            if r["long101-150"][1] >= 0.90 and r["train<=50"][1] >= 0.99:
                log("LENGTH-GENERALISED: long exact-match >= 0.90")
                break
        if time.time() - t0 > args.wall_cap_s:
            log(f"WALL CAP reached at step {step}")
            break
    r = {}
    for name, (lo, hi) in [("train<=50", (1, 50)), ("mid51-100", (51, 100)),
                           ("long101-150", (101, 150))]:
        ta, sa = evaluate(model, rng, lo, hi, n_seq=64)
        r[name] = (ta, sa)
    log("FINAL: " + " | ".join(f"{k}: tok {v[0]:.3f} seq {v[1]:.3f}"
                               for k, v in r.items()))
    torch.save({"state": model.state_dict(), "task": "unique-copy",
                "d": args.d, "layers": args.layers, "heads": args.heads,
                "drop": args.drop, "lr": args.lr, "seed": args.seed,
                "steps": step, "final": r, "wall_s": round(time.time() - t0, 1)},
               args.out)
    log(f"saved {args.out} wall {time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
