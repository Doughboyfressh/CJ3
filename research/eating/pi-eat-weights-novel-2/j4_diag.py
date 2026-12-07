"""Diagnostic: why is the 3-input 2-layer donor stuck at chance loss?
Train for 1,500 steps at (d=128, lr=1e-3, wd=1.0) — matching the warm
donor's width — and print loss + TRAIN accuracy every 100 steps.
If the loss moves, width was the issue; retrain the full donor at d=128.
If it stays at chance, try (lr=3e-3, wd=0.1) next.
"""
import sys, time
import torch
import torch.nn.functional as F
sys.path.insert(0, "/home/hatch/workspace/pi-eat-weights-novel-2")
from j4_prior3 import TwoLayer3, all_triples, P  # noqa: E402

torch.set_num_threads(2)


def probe(d=128, lr=1e-3, wd=1.0, steps=1500, seed=0):
    a_all, b_all, c_all = all_triples()
    y_all = (((a_all + b_all) % P) + c_all) % P
    torch.manual_seed(999)
    perm = torch.randperm(len(a_all))
    tr_idx = perm[:430000]
    torch.manual_seed(seed)
    model = TwoLayer3(d=d)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    def xy(idx):
        return torch.stack([a_all[idx], b_all[idx], c_all[idx],
                            torch.full_like(a_all[idx], P)], dim=1)

    def train_acc(idx):
        model.eval()
        with torch.no_grad():
            outs = []
            for i in range(0, len(idx), 4096):
                outs.append(model(xy(idx[i:i+4096])).argmax(-1))
            return (torch.cat(outs) == y_all[idx]).float().mean().item()

    t0 = time.time()
    for step in range(1, steps + 1):
        model.train()
        idx = tr_idx[torch.randint(0, len(tr_idx), (512,))]
        opt.zero_grad()
        loss = F.cross_entropy(model(xy(idx)), y_all[idx])
        loss.backward(); opt.step()
        if step % 100 == 0 or step == 1:
            tr = train_acc(tr_idx[:4096])
            print(f"  [diag d={d} lr={lr} wd={wd}] step {step} loss "
                  f"{loss.item():.4f} train_acc {tr:.4f} ({time.time()-t0:.0f}s)",
                  flush=True)


if __name__ == "__main__":
    probe(d=128, lr=1e-3, wd=1.0, steps=1500)
