"""Direction 1 follow-up — correct extraction from the curriculum donor.

The main run's decode_intermediate regressed the WRONG WAY: it fitted the
128-dim hidden state H on 17 Fourier features of s (asking whether each
hidden dim is a linear function of Fourier(s)). The right decode test is
the FORWARD direction — regress Fourier(s) on H (whether s is linearly
decodable FROM h). The out head is linear and recovers logits from h, so
the forward direction is the one that must work if the intermediate is
really there.

This script (loads donor_s2.pt, no retraining):
  (a) forward decode: ridge R^2 of Fourier(s), Fourier(c), Fourier(a),
      Fourier(b) on the frozen layer-1 hidden state at '='.
  (b) cold extraction from layer 2: fit layer 2's MLP pre-activations z_h
      as separable-Fourier functions of (s, c) (33 terms, 8 frequencies
      per side — the C_ab8 method from round 3 Idea 1), and as
      tensor-product Fourier functions (289 terms). Then the staged
      replacement: fitted z -> ReLU -> mlp2[2] -> residual -> ln4 -> out,
      argmax vs the donor on 20k held-out triples. Full size accounting
      vs the 1,442,897-triple behaviour table.
"""
import json, time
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

def fourier_np(v, freqs):
    v = np.asarray(v, dtype=np.float64)
    cols = [np.ones(len(v))]
    for k in freqs:
        cols.append(np.cos(2 * np.pi * k * v / P))
        cols.append(np.sin(2 * np.pi * k * v / P))
    return np.stack(cols, axis=1)

def ridge_fit_r2(X, Y, lam=1.0):
    """Fit Y ~ X by ridge; return (W, per-target R^2 mean). X, Y numpy."""
    Xm, Ym = X.mean(0), Y.mean(0)
    Xc, Yc = X - Xm, Y - Ym
    A = Xc.T @ Xc + lam * np.eye(X.shape[1])
    W = np.linalg.solve(A, Xc.T @ Yc)
    pred = Xc @ W
    ss_res = ((Yc - pred) ** 2).sum(0)
    ss_tot = (Yc ** 2).sum(0)
    r2 = 1 - ss_res / np.maximum(ss_tot, 1e-12)
    return W, Xm, Ym, float(np.mean(r2)), r2

def main():
    t0 = time.time()
    ck = torch.load("donor_s2.pt")
    two = d1.TwoLayer(d=ck["d"])
    two.load_state_dict(ck["state"])
    two.eval()
    res = {"donor_test_acc": ck["test_acc"]}
    # sample triples
    g = torch.Generator().manual_seed(31337)
    n = 20000
    a = torch.randint(0, P, (n,), generator=g)
    b = torch.randint(0, P, (n,), generator=g)
    c = torch.randint(0, P, (n,), generator=g)
    s = (a + b) % P
    y = (s + c) % P
    with torch.no_grad():
        H1s, Z2s, PREs = [], [], []
        for i in range(0, n, 4096):
            x = d1.xy(a[i:i+4096], b[i:i+4096], c[i:i+4096])
            h1 = two.layer1_out(x)
            H1s.append(h1[:, -1, :].numpy().astype(np.float64))
            # layer 2 staged pass, capturing pre-activations
            h = two.ln3(h1 + two.attn2(h1, h1, h1, need_weights=False)[0])
            PREs.append(h[:, -1, :].numpy().astype(np.float64))
            z = two.mlp2[0](h)
            Z2s.append(z[:, -1, :].numpy().astype(np.float64))
        H1 = np.concatenate(H1s)
        PRE = np.concatenate(PREs)
        Z2 = np.concatenate(Z2s)
    # (a) forward decode: Fourier(v) ~ H1
    dec = {}
    for name, v in (("s", s), ("c", c), ("a", a), ("b", b)):
        F8 = fourier_np(v.numpy(), range(1, 9))
        _, _, _, r2m, _ = ridge_fit_r2(H1, F8, lam=1.0)
        dec[f"R2_forward_Fourier8({name})_from_H1"] = r2m
    res["decode_forward"] = dec
    print(f"[decode] {dec}", flush=True)
    # (b) separable-Fourier fit of layer-2 z in (s, c)
    Fsep = np.concatenate([fourier_np(s.numpy(), range(1, 9)),
                           fourier_np(c.numpy(), range(1, 9))[:, 1:]], axis=1)  # 33 terms
    Wsep, Xm, Ym, r2_sep, r2_per = ridge_fit_r2(Fsep, Z2, lam=1.0)
    res["layer2_z_separable"] = {"terms": 33, "R2_median": float(np.median(r2_per)),
                                 "R2_mean": r2_sep,
                                 "coefs": int(Wsep.size)}
    print(f"[z-fit] separable R2 median {np.median(r2_per):.4f} mean {r2_sep:.4f}", flush=True)
    # tensor-product fit (289 terms)
    Fa = fourier_np(s.numpy(), range(1, 9))
    Fc = fourier_np(c.numpy(), range(1, 9))
    Ftp = np.einsum("ni,nj->nij", Fa, Fc).reshape(n, -1)  # 17x17 = 289
    Wtp, Xmt, Ymt, r2_tp, r2_tp_per = ridge_fit_r2(Ftp, Z2, lam=1.0)
    res["layer2_z_tensorproduct"] = {"terms": 289, "R2_median": float(np.median(r2_tp_per)),
                                     "R2_mean": r2_tp, "coefs": int(Wtp.size)}
    print(f"[z-fit] tensor R2 median {np.median(r2_tp_per):.4f} mean {r2_tp:.4f}", flush=True)
    # staged replacement argmax vs donor, for both fits
    with torch.no_grad():
        # donor logits on the same triples
        logits_d = []
        for i in range(0, n, 4096):
            logits_d.append(two(d1.xy(a[i:i+4096], b[i:i+4096], c[i:i+4096])))
        pred_d = torch.cat(logits_d).argmax(-1).numpy()
    def staged_argmax(W, Xm_, Ym_, Feat):
        Zhat = (Feat - Xm_) @ W + Ym_
        Zhat_t = torch.tensor(Zhat, dtype=torch.float32)
        PRE_t = torch.tensor(PRE, dtype=torch.float32)
        with torch.no_grad():
            h = two.ln4(PRE_t + two.mlp2[2](torch.relu(Zhat_t)))
            logits = two.out(h)
        return logits.argmax(-1).numpy()
    for name, (W, Xm_, Ym_, F) in (("separable", (Wsep, Xm, Ym, Fsep)),
                                    ("tensor", (Wtp, Xmt, Ymt, Ftp))):
        pred = staged_argmax(W, Xm_, Ym_, F)
        acc = float(np.mean(pred == pred_d))
        res[f"layer2_staged_argmax_{name}"] = acc
        print(f"[staged] {name}: argmax vs donor {acc:.4f}", flush=True)
    # (c) follow-ups: does layer 2 use the intermediate s, or recompute
    # from (a, b, c)? Fit z as separable Fourier in (a, b, c) (49 terms)
    # and decode with the full 56-frequency basis.
    Fabc = np.concatenate([fourier_np(a.numpy(), range(1, 9)),
                           fourier_np(b.numpy(), range(1, 9))[:, 1:],
                           fourier_np(c.numpy(), range(1, 9))[:, 1:]], axis=1)
    Wabc, Xm_abc, Ym_abc, r2_abc, r2_abc_per = ridge_fit_r2(Fabc, Z2, lam=1.0)
    res["layer2_z_separable_abc"] = {"terms": 49, "R2_median": float(np.median(r2_abc_per)),
                                     "R2_mean": r2_abc, "coefs": int(Wabc.size)}
    print(f"[z-fit] separable(a,b,c) R2 median {np.median(r2_abc_per):.4f} mean {r2_abc:.4f}", flush=True)
    dec56 = {}
    for name, v in (("s", s), ("a", a), ("b", b)):
        F56 = fourier_np(v.numpy(), range(1, 57))
        _, _, _, r2m, _ = ridge_fit_r2(H1, F56, lam=1.0)
        dec56[f"R2_forward_Fourier56({name})_from_H1"] = r2m
    res["decode_forward56"] = dec56
    print(f"[decode56] {dec56}", flush=True)
    # sanity: is the final answer y linearly decodable from layer 2's output?
    with torch.no_grad():
        H2s = []
        for i in range(0, n, 4096):
            x = d1.xy(a[i:i+4096], b[i:i+4096], c[i:i+4096])
            h1 = two.layer1_out(x)
            h = two.ln3(h1 + two.attn2(h1, h1, h1, need_weights=False)[0])
            h = two.ln4(h + two.mlp2(h))
            H2s.append(h[:, -1, :].numpy().astype(np.float64))
        H2 = np.concatenate(H2s)
    Fy = fourier_np(y.numpy(), range(1, 9))
    _, _, _, r2y, _ = ridge_fit_r2(H2, Fy, lam=1.0)
    res["decode_y_from_H2"] = r2y
    print(f"[decode] Fourier8(y) from H2 R2 {r2y:.4f}", flush=True)
    # size accounting (constants): z-fit coefs + exact downstream
    # downstream: mlp2[2] (512x128) + out (128x113) + ln4 (256) + biases
    n_down = 512 * 128 + 128 * 113 + 256 + 512 + 113
    res["size"] = {
        "z_fit_coefs_separable": int(Wsep.size),
        "z_fit_coefs_tensor": int(Wtp.size),
        "exact_downstream_consts": int(n_down),
        "total_separable": int(Wsep.size + n_down),
        "total_tensor": int(Wtp.size + n_down),
        "behaviour_table_entries": P ** 3,
    }
    res["wall_s"] = time.time() - t0
    with open("d1_extract.json", "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2), flush=True)

if __name__ == "__main__":
    main()
