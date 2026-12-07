"""Step 1 — train a tiny MLP donor on an ARBITRARY mapping.

Task: input token a in {0..p-1}, output pi(a), pi a fixed random permutation.
The donor is a 1-hidden-layer MLP on one-hot(a): this is the Geva key-value
setting in its cleanest form — hidden unit h has key = row h of W1 (plus
bias) and value = column h of W2. The question Step 1 answers: does gradient
descent store an arbitrary mapping as DISCRETE key->value pairs (each unit
keyed to one input, voting for one output — readable cold), or as a
distributed code (each unit firing on many inputs — not readable as pairs)?

Training is on ALL p pairs (a lookup has no generalisation split; the donor
must memorise the table). Full batch, AdamW, early stop at train acc 1.0.

Usage:
  python3 s1_train.py --hidden 256 --wd 1.0 --seed 0 --out donor_perm_h256_wd1.pt
"""
import argparse, json, time
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=int, default=113)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--wd", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--perm-seed", type=int, default=0,
                    help="seed for the random permutation (the content)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--log", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    p = args.p
    g = torch.Generator().manual_seed(args.perm_seed)
    perm = torch.randperm(p, generator=g)  # pi: input a -> perm[a]
    x = torch.eye(p)                        # one-hot inputs (p, p)
    y = perm                                # targets

    model = nn.Sequential(nn.Linear(p, args.hidden), nn.ReLU(),
                          nn.Linear(args.hidden, p))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    logf = open(args.log, "w") if args.log else None
    def log(msg):
        print(msg, flush=True)
        if logf:
            logf.write(msg + "\n"); logf.flush()

    t0 = time.time()
    step = 0
    for step in range(1, args.steps + 1):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == 1:
            model.eval()
            with torch.no_grad():
                acc = (model(x).argmax(-1) == y).float().mean().item()
            log(f"step {step} loss {loss.item():.4f} train_acc {acc:.4f} "
                f"elapsed {time.time()-t0:.0f}s")
            if acc >= 1.0:
                log(f"STOP: train acc 1.0 at step {step}")
                break
    model.eval()
    with torch.no_grad():
        acc = (model(x).argmax(-1) == y).float().mean().item()
    log(f"FINAL train_acc {acc:.4f} steps {step} wall {time.time()-t0:.0f}s")
    if args.out:
        torch.save({"state": model.state_dict(), "arch": "mlp1", "p": p,
                    "hidden": args.hidden, "wd": args.wd, "lr": args.lr,
                    "seed": args.seed, "perm_seed": args.perm_seed,
                    "perm": perm, "train_acc": acc, "steps": step},
                   args.out)
        log(f"saved {args.out}")

if __name__ == "__main__":
    main()
