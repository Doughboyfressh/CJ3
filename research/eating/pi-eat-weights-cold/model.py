"""TinyTransformer definition, copied from the warm prototype's train_donor.py
(~/workspace/pi-eat-weights-prototype/train_donor.py) for verification ONLY.
verify.py is the only script that imports this; cold.py never does."""
import torch
import torch.nn as nn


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
        h = self.tok(x) + self.pos(torch.arange(3, device=x.device))
        h = self.ln1(h + self.attn(h, h, h, need_weights=False)[0])
        h = self.ln2(h + self.mlp(h))
        return self.out(h[:, -1, :])  # logits at '=' position


def load_donor(path):
    ck = torch.load(path, map_location="cpu")
    m = TinyTransformer(ck["p"], d=ck["d"], heads=ck["heads"])
    m.load_state_dict(ck["state"])
    m.eval()
    return m, ck
