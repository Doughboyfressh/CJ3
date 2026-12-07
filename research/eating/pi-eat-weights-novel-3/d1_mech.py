"""Direction 1 mechanism check — is the curriculum donor Fourier at all?

The extraction found layer-2 z is not Fourier in (s,c) or (a,b,c)
(R^2 ~0.002-0.003), and s is only weakly decodable from layer-1 h
(R^2 0.155). But the model scores 0.9999. Two hypotheses:
  (H1) the curriculum donor uses a NON-Fourier mechanism (the distractor
       and/or the curriculum changed what gradient descent finds);
  (H2) the decode test itself is weak (e.g. LayerNorm makes the relation
       nonlinear), and the warm donor would score just as low.
The control is the warm donor (donor_grok.pt): run the SAME forward
decode on its hidden state, and the SAME Fourier analysis of its
embeddings/out head, and compare.
"""
import json
import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(2)
P = 113

import importlib.util
spec = importlib.util.spec_from_file_location("d1", "d1_curriculum.py")
d1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d1)
spec2 = importlib.util.spec_from_file_location(
    "td", "../pi-eat-weights-prototype/train_donor.py")
td = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(td)

def fourier_np(v, freqs):
    v = np.asarray(v, dtype=np.float64)
    cols = [np.ones(len(v))]
    for k in freqs:
        cols.append(np.cos(2 * np.pi * k * v / P))
        cols.append(np.sin(2 * np.pi * k * v / P))
    return np.stack(cols, axis=1)

def ridge_r2(X, Y, lam=1.0):
    Xm, Ym = X.mean(0), Y.mean(0)
    Xc, Yc = X - Xm, Y - Ym
    A = Xc.T @ Xc + lam * np.eye(X.shape[1])
    W = np.linalg.solve(A, Xc.T @ Yc)
    pred = Xc @ W
    ss_res = ((Yc - pred) ** 2).sum(0)
    ss_tot = (Yc ** 2).sum(0)
    return float(np.mean(1 - ss_res / np.maximum(ss_tot, 1e-12)))

def fourier_r2_rows(Wmat, freqs=range(1, 9)):
    """Median R^2 of each row of Wmat (indexed by token) as a Fourier
    function of the token index."""
    n = Wmat.shape[0]
    F = fourier_np(np.arange(n), freqs)
    r2s = []
    for j in range(Wmat.shape[1]):
        r2s.append(ridge_r2(F, Wmat[:, j:j+1].astype(np.float64)))
    return float(np.median(r2s))

def main():
    res = {}
    g = torch.Generator().manual_seed(777)
    n = 20000
    a = torch.randint(0, P, (n,), generator=g)
    b = torch.randint(0, P, (n,), generator=g)
    s = (a + b) % P
    # --- warm donor ---
    ck = torch.load("../pi-eat-weights-prototype/donor_grok.pt")
    warm = td.TinyTransformer(P, d=ck["d"], heads=ck["heads"])
    warm.load_state_dict(ck["state"])
    warm.eval()
    with torch.no_grad():
        hs = []
        for i in range(0, n, 4096):
            x = torch.stack([a[i:i+4096], b[i:i+4096],
                             torch.full_like(a[i:i+4096], P)], dim=1)
            h = warm.tok(x) + warm.pos(torch.arange(3))
            h = warm.ln1(h + warm.attn(h, h, h, need_weights=False)[0])
            h = warm.ln2(h + warm.mlp(h))
            hs.append(h[:, -1, :].numpy().astype(np.float64))
        H_warm = np.concatenate(hs)
    F8 = fourier_np(s.numpy(), range(1, 9))
    F56 = fourier_np(s.numpy(), range(1, 57))
    res["warm_decode_Fourier8(s)_from_h"] = ridge_r2(H_warm, F8)
    res["warm_decode_Fourier56(s)_from_h"] = ridge_r2(H_warm, F56)
    res["warm_tok_Fourier8_median_R2"] = fourier_r2_rows(
        warm.tok.weight.detach().numpy()[:P])
    res["warm_out_Fourier8_median_R2"] = fourier_r2_rows(
        warm.out.weight.detach().numpy())
    print(f"[warm] decode8 {res['warm_decode_Fourier8(s)_from_h']:.4f} "
          f"decode56 {res['warm_decode_Fourier56(s)_from_h']:.4f} "
          f"tok R2 {res['warm_tok_Fourier8_median_R2']:.4f} "
          f"out R2 {res['warm_out_Fourier8_median_R2']:.4f}", flush=True)
    # --- stage-1 donor (curriculum) ---
    ck1 = torch.load("donor_s1_d128.pt")
    one = d1.OneLayer(d=ck1["d"])
    one.load_state_dict(ck1["state"])
    one.eval()
    c = torch.randint(0, P, (n,), generator=g)
    with torch.no_grad():
        hs = []
        for i in range(0, n, 4096):
            x = d1.xy(a[i:i+4096], b[i:i+4096], c[i:i+4096])
            h = one.tok(x) + one.pos(torch.arange(4))
            h = one.ln1(h + one.attn(h, h, h, need_weights=False)[0])
            h = one.ln2(h + one.mlp(h))
            hs.append(h[:, -1, :].numpy().astype(np.float64))
        H_s1 = np.concatenate(hs)
    res["s1_decode_Fourier8(s)_from_h"] = ridge_r2(H_s1, F8)
    res["s1_decode_Fourier56(s)_from_h"] = ridge_r2(H_s1, F56)
    res["s1_tok_Fourier8_median_R2"] = fourier_r2_rows(
        one.tok.weight.detach().numpy()[:P])
    res["s1_out_Fourier8_median_R2"] = fourier_r2_rows(
        one.out.weight.detach().numpy())
    print(f"[s1] decode8 {res['s1_decode_Fourier8(s)_from_h']:.4f} "
          f"decode56 {res['s1_decode_Fourier56(s)_from_h']:.4f} "
          f"tok R2 {res['s1_tok_Fourier8_median_R2']:.4f} "
          f"out R2 {res['s1_out_Fourier8_median_R2']:.4f}", flush=True)
    with open("d1_mech.json", "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2), flush=True)

if __name__ == "__main__":
    main()
