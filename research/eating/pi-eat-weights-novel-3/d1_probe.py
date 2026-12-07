"""Direction 1 probe — is s in layer-1 h nonlinearly?

The linear/Fourier decode found s only weakly decodable from H1
(R^2 0.155, vs 0.313 for the warm donor), and the embeddings are
non-Fourier (tok R^2 0.052 vs warm 0.213). Two readings:
  (i) s is genuinely not in H1 in a usable form (layer 2 recomputes
      from a, b, c directly);
  (ii) s IS in H1 but nonlinearly (LayerNorm + a non-Fourier mechanism),
      so linear/Fourier probes miss it.
A small MLP probe distinguishes them: if an MLP decodes s from H1 at
~100%, s is present (reading ii); if it also fails, s is absent
(reading i). Same probe for a, b, c from H1, and for y from H2.
"""
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)
P = 113

import importlib.util
spec = importlib.util.spec_from_file_location("d1", "d1_curriculum.py")
d1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d1)

def mlp_probe(X, y, hidden=128, steps=3000, seed=0, tag=""):
    torch.manual_seed(seed)
    n = len(X)
    perm = torch.randperm(n)
    tr, te = perm[:int(n * 0.8)], perm[int(n * 0.8):]
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)
    net = nn.Sequential(nn.Linear(X.shape[1], hidden), nn.ReLU(),
                        nn.Linear(hidden, hidden), nn.ReLU(),
                        nn.Linear(hidden, P))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.0)
    for step in range(1, steps + 1):
        net.train()
        idx = tr[torch.randint(0, len(tr), (512,))]
        opt.zero_grad()
        loss = F.cross_entropy(net(X_t[idx]), y_t[idx])
        loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        pred = net(X_t[te]).argmax(-1)
        acc = (pred == y_t[te]).float().mean().item()
    print(f"[probe] {tag}: test acc {acc:.4f}", flush=True)
    return acc

def main():
    ck = torch.load("donor_s2.pt")
    two = d1.TwoLayer(d=ck["d"])
    two.load_state_dict(ck["state"])
    two.eval()
    g = torch.Generator().manual_seed(555)
    n = 20000
    a = torch.randint(0, P, (n,), generator=g)
    b = torch.randint(0, P, (n,), generator=g)
    c = torch.randint(0, P, (n,), generator=g)
    s = (a + b) % P
    y = (s + c) % P
    with torch.no_grad():
        H1s, H2s = [], []
        for i in range(0, n, 4096):
            x = d1.xy(a[i:i+4096], b[i:i+4096], c[i:i+4096])
            h1 = two.layer1_out(x)
            H1s.append(h1[:, -1, :].numpy().astype(np.float64))
            h = two.ln3(h1 + two.attn2(h1, h1, h1, need_weights=False)[0])
            h = two.ln4(h + two.mlp2(h))
            H2s.append(h[:, -1, :].numpy().astype(np.float64))
        H1 = np.concatenate(H1s)
        H2 = np.concatenate(H2s)
    res = {}
    res["mlp_decode_s_from_H1"] = mlp_probe(H1, s.numpy(), tag="s from H1")
    res["mlp_decode_a_from_H1"] = mlp_probe(H1, a.numpy(), tag="a from H1")
    res["mlp_decode_b_from_H1"] = mlp_probe(H1, b.numpy(), tag="b from H1")
    res["mlp_decode_c_from_H1"] = mlp_probe(H1, c.numpy(), tag="c from H1")
    res["mlp_decode_y_from_H2"] = mlp_probe(H2, y.numpy(), tag="y from H2")
    res["mlp_decode_y_from_H1"] = mlp_probe(H1, y.numpy(), tag="y from H1")
    with open("d1_probe.json", "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2), flush=True)

if __name__ == "__main__":
    main()
