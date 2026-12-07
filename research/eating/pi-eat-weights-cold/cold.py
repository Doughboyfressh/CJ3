"""Cold weight extraction for the grokked mod-113 donor.

COLD RULE (auditable): this script loads only weight tensors from the
checkpoint and does linear algebra on them (SVD, Fourier, matrix products,
bilinear forms). It never instantiates the model, never runs a forward pass,
never evaluates the donor on any input. The ONLY script allowed to run the
donor is verify.py, which reads the extracted programs from programs.json.

Donor: 1-layer transformer, d=128, 4 heads, mlp 512, sequence [a, b, '='],
predicts (a+b)%113 at '='. Architecture (from train_donor.py, warm prototype):
  h = tok(x) + pos ; h = ln1(h + attn(h,h,h)) ; h = ln2(h + mlp(h))
  logits = out(h[:, -1, :])
  attn.in_proj_weight rows [0:128]=Q, [128:256]=K, [256:384]=V (per head 32-dim)
  mlp.0.weight rows = keys (512), mlp.2.weight cols = values (512)

Analyses (all cold):
  A1  Fourier energy of the token embedding (rows 0..112) per frequency.
  A2  Singular-value spectra vs Marchenko-Pastur edge, every weight matrix.
  A3  MLP key-value pairs in the Fourier basis: does neuron i's key detect the
      frequency its value writes? (Geva et al. 2021 key-value identity.)
  A4  Attention circuits in the Fourier basis: OV matrix M_OV = W_out W_O W_V
      W_E (113x113) 2D-Fourier diagonal; QK score Fourier per head.
  T0/T1  Translation to a Fourier-form program:
      P(a,b) = argmax_c sum_{k in F} A_k cos(2 pi k (a+b-c) / 113)
      T0: unit amplitudes, F from A1.  T1: amplitudes from A4 OV diagonal.

Nulls (all cold, weight transformations only):
  N-random  Gaussian matrices matched in shape/scale (embedding, MLP, OV).
  N-shuffle-mlp  permute mlp.2.weight columns (break key-value pairings).
  N-shuffle-ov   permute out_proj.weight columns (break OV circuit).
"""
import json, math, sys, time
import torch

torch.set_num_threads(2)
P = 113
DONOR = "/home/hatch/workspace/pi-eat-weights-prototype/donor_grok.pt"
OUT = "/home/hatch/workspace/pi-eat-weights-cold/programs.json"

def load_state(path):
    ck = torch.load(path, map_location="cpu")
    return ck["state"]

def fourier_energy_rows(E):
    """E: (V, d) rows = token vectors. Return energy per frequency k=0..V//2."""
    F = torch.fft.rfft(E, dim=0)  # (V//2+1, d) complex
    return (F.real ** 2 + F.imag ** 2).sum(dim=1)  # (V//2+1,)

def mp_edge(W):
    """Marchenko-Pastur upper edge for iid entries with W's std. Returns
    (edge, singular values, n_above, energy_frac_above)."""
    m, n = W.shape
    sigma = W.std().item()
    edge = sigma * (math.sqrt(m) + math.sqrt(n))
    s = torch.linalg.svdvals(W)
    above = s[s > edge]
    return edge, s, len(above), (above ** 2).sum().item() / (s ** 2).sum().item()

def random_like(W, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(W.shape, generator=g, dtype=W.dtype) * W.std()

def apply_transform(sd, kind):
    """Weight-only transformation for nulls. Returns a new state dict."""
    import copy
    sd = {k: v.clone() for k, v in sd.items()}
    if kind == "none":
        return sd
    if kind == "shuffle-mlp":
        g = torch.Generator().manual_seed(7)
        perm = torch.randperm(sd["mlp.2.weight"].shape[1], generator=g)
        sd["mlp.2.weight"] = sd["mlp.2.weight"][:, perm]
        return sd
    if kind == "shuffle-ov":
        g = torch.Generator().manual_seed(11)
        perm = torch.randperm(sd["attn.out_proj.weight"].shape[1], generator=g)
        sd["attn.out_proj.weight"] = sd["attn.out_proj.weight"][:, perm]
        return sd
    if kind == "random":
        for k in list(sd.keys()):
            if sd[k].dim() >= 2:
                g = torch.Generator().manual_seed(13)
                sd[k] = torch.randn(sd[k].shape, generator=g,
                                    dtype=sd[k].dtype) * sd[k].std()
        return sd
    raise ValueError(kind)

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--transform", default="none",
                    choices=["none", "shuffle-mlp", "shuffle-ov", "random"])
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    t0 = time.time()
    sd = apply_transform(load_state(DONOR), args.transform)
    E = sd["tok.weight"][:P].double()          # (113, 128) value tokens
    E_eq = sd["tok.weight"][P].double()        # '=' token
    pos = sd["pos.weight"].double()            # (3, 128)
    Wqkv = sd["attn.in_proj_weight"].double()  # (384, 128)
    Wo = sd["attn.out_proj.weight"].double()   # (128, 128)
    Wup = sd["mlp.0.weight"].double()          # (512, 128) keys = rows
    Wdown = sd["mlp.2.weight"].double()        # (128, 512) values = cols
    Wout = sd["out.weight"].double()           # (113, 128) unembedding
    ln1_g = sd["ln1.weight"].double()
    d, heads, hd = 128, 4, 32
    res = {}

    # ---- A1: embedding Fourier ----
    fe = fourier_energy_rows(E)
    total = fe[1:].sum().item()  # exclude DC
    # null: 20 random embeddings, same shape/std; max per-frequency energy
    null_max = 0.0
    null_mean = torch.zeros_like(fe)
    for s in range(20):
        fn = fourier_energy_rows(random_like(E, seed=1000 + s))
        null_max = max(null_max, fn[1:].max().item())
        null_mean += fn
    null_mean /= 20
    sig_freqs = [k for k in range(1, P // 2 + 1) if fe[k].item() > null_max]
    sig_energy = sum(fe[k].item() for k in sig_freqs) / total
    top = torch.topk(fe[1:], 8).indices + 1
    res["A1_embedding_fourier"] = {
        "top_freqs": [int(k) for k in top.tolist()],
        "top_energies_frac": [round(fe[k].item() / total, 4) for k in top.tolist()],
        "null_max_frac": round(null_max / total, 4),
        "null_mean_max_frac": round(null_mean[1:].max().item() / total, 4),
        "signal_freqs_above_null": sig_freqs,
        "signal_energy_frac": round(sig_energy, 4),
        "dc_frac": round(fe[0].item() / fe.sum().item(), 4),
    }
    print("A1 top freqs:", res["A1_embedding_fourier"]["top_freqs"],
          "energy:", res["A1_embedding_fourier"]["top_energies_frac"])
    print("A1 signal freqs above random null:", sig_freqs,
          "energy frac:", round(sig_energy, 4))

    # ---- A2: SVD vs Marchenko-Pastur ----
    mats = {"tok": sd["tok.weight"].double(), "pos": sd["pos.weight"].double(),
            "in_proj": Wqkv, "out_proj": Wo, "mlp_up": Wup, "mlp_down": Wdown,
            "out": Wout}
    a2 = {}
    for name, W in mats.items():
        edge, s, n_above, efrac = mp_edge(W)
        # empirical null: max singular value of 5 random matrices same shape/std
        rmax = 0.0
        for seed in range(5):
            rmax = max(rmax, torch.linalg.svdvals(random_like(W, seed=2000 + seed)).max().item())
        a2[name] = {"shape": list(W.shape), "mp_edge": round(edge, 3),
                    "top_sv": round(s[0].item(), 3),
                    "n_above_mp_edge": n_above,
                    "energy_frac_above_edge": round(efrac, 4),
                    "random_max_sv": round(rmax, 3),
                    "top5_sv": [round(v, 3) for v in s[:5].tolist()]}
    res["A2_svd_vs_mp"] = a2
    for name, v in a2.items():
        print(f"A2 {name:9s} top_sv {v['top_sv']:7.3f} mp_edge {v['mp_edge']:6.3f} "
              f"random_max {v['random_max_sv']:6.3f} n_above {v['n_above_mp_edge']:3d} "
              f"energy_frac {v['energy_frac_above_edge']:.3f}")

    # ---- Fourier basis directions from the embedding ----
    # For frequency k: c_k = sum_t E[t] * exp(-2 pi i k t / P)  (complex 128-vec)
    t = torch.arange(P, dtype=torch.float64)
    F_all = torch.fft.rfft(E, dim=0)  # (57, 128) complex
    # basis directions: real and imaginary parts, normalised
    def fourier_dirs(freqs):
        dirs = {}
        for k in freqs:
            re, im = F_all[k].real, F_all[k].imag
            if re.norm() > 0:
                dirs[(k, "re")] = re / re.norm()
            if im.norm() > 0:
                dirs[(k, "im")] = im / im.norm()
        return dirs
    dirs = fourier_dirs(sig_freqs)
    # energy of a 128-vector in the Fourier subspace (span of dirs)
    if dirs:
        B = torch.stack(list(dirs.values()), dim=1)  # (128, 2*|F|)
        Q, _ = torch.linalg.qr(B)  # orthonormal basis of the subspace
    else:
        Q = None

    def subspace_energy_frac(v):
        """Fraction of ||v||^2 inside the embedding Fourier subspace."""
        if Q is None:
            return 0.0
        return (Q.T @ v).pow(2).sum().item() / max(v.pow(2).sum().item(), 1e-12)

    # ---- A3: MLP key-value pairs in the Fourier basis ----
    # key frequency: project key (gamma-scaled for ln1 gain) onto each freq dir
    # value frequency: DFT of W_out @ v_i over the vocab axis
    n_neu = Wup.shape[0]
    if not sig_freqs:
        res["A3_mlp_key_value"] = {
            "n_neurons": n_neu, "signal_freqs": [],
            "note": "no signal frequencies in A1; A3 abstains (no basis)",
            "match_frac_key_freq_eq_value_freq": None,
            "match_frac_shuffled_pairing": None,
            "match_frac_random_weights": None,
            "mean_key_fourier_subspace_frac": None,
            "mean_value_fourier_subspace_frac": None,
            "mean_key_dominant_freq_energy_frac": None,
            "mean_value_dominant_freq_energy_frac": None,
        }
        print("A3 abstains: no signal frequencies")
        key_dom_freq = None
    else:
        key_dom, val_dom, key_frac, val_frac = [], [], [], []
        key_sub, val_sub = [], []  # subspace energy fractions
        Wout_d = Wout
        for i in range(n_neu):
            k = Wup[i] * ln1_g  # gamma-scaled key (ln1 gain approximation)
            # key: energy per frequency = |proj onto re|^2 + |proj onto im|^2
            ke = []
            for fk in sig_freqs:
                c = F_all[fk]
                # project k onto the (complex) Fourier direction c/|c|
                cn = c / c.norm()
                ke.append(((k @ cn.real).item() ** 2 + (k @ cn.imag).item() ** 2))
            ke = torch.tensor(ke)
            key_dom.append(int(torch.argmax(ke).item()))
            key_frac.append((ke.max() / ke.sum()).item() if ke.sum() > 0 else 0.0)
            key_sub.append(subspace_energy_frac(Wup[i]))
            # value: logits pattern through unembedding, DFT over vocab
            w = Wout_d @ Wdown[:, i]
            fw = torch.fft.rfft(w)
            ve = (fw.real ** 2 + fw.imag ** 2)[1:]  # freq 1..56
            val_dom.append(int(torch.argmax(ve).item()) + 1)
            val_frac.append((ve.max() / ve.sum()).item() if ve.sum() > 0 else 0.0)
            val_sub.append(subspace_energy_frac(Wdown[:, i]))
        key_dom = torch.tensor(key_dom)
        val_dom = torch.tensor(val_dom)
        val_dom_freq = torch.tensor([v for v in val_dom.tolist()])
        key_dom_freq = torch.tensor([sig_freqs[j] for j in key_dom.tolist()])
        match = (key_dom_freq == val_dom_freq).float().mean().item()
        # shuffle null: permute value columns
        g = torch.Generator().manual_seed(7)
        perm = torch.randperm(n_neu, generator=g)
        Wdown_shuf = Wdown[:, perm]
        match_shuf = 0
        for i in range(n_neu):
            w = Wout_d @ Wdown_shuf[:, i]
            fw = torch.fft.rfft(w)
            ve = (fw.real ** 2 + fw.imag ** 2)[1:]
            if int(torch.argmax(ve).item()) + 1 == int(key_dom_freq[i].item()):
                match_shuf += 1
        match_shuf /= n_neu
        # random null: random keys/values same shapes/stds
        key_r = random_like(Wup, seed=3001)
        val_r = random_like(Wdown, seed=3002)
        match_rand = 0
        for i in range(n_neu):
            k = key_r[i] * ln1_g
            ke = []
            for fk in sig_freqs:
                c = F_all[fk]
                cn = c / c.norm()
                ke.append(((k @ cn.real).item() ** 2 + (k @ cn.imag).item() ** 2))
            kd = sig_freqs[int(torch.argmax(torch.tensor(ke)).item())]
            w = Wout_d @ val_r[:, i]
            fw = torch.fft.rfft(w)
            ve = (fw.real ** 2 + fw.imag ** 2)[1:]
            if int(torch.argmax(ve).item()) + 1 == kd:
                match_rand += 1
        match_rand /= n_neu
        res["A3_mlp_key_value"] = {
            "n_neurons": n_neu,
            "signal_freqs": sig_freqs,
            "match_frac_key_freq_eq_value_freq": round(match, 4),
            "match_frac_shuffled_pairing": round(match_shuf, 4),
            "match_frac_random_weights": round(match_rand, 4),
            "mean_key_fourier_subspace_frac": round(sum(key_sub) / n_neu, 4),
            "mean_value_fourier_subspace_frac": round(sum(val_sub) / n_neu, 4),
            "mean_key_dominant_freq_energy_frac": round(sum(key_frac) / n_neu, 4),
            "mean_value_dominant_freq_energy_frac": round(sum(val_frac) / n_neu, 4),
        }
        print("A3 match frac:", round(match, 4), "shuffled:", round(match_shuf, 4),
              "random:", round(match_rand, 4))
        print("A3 mean key subspace frac:", round(sum(key_sub) / n_neu, 4),
              "mean value subspace frac:", round(sum(val_sub) / n_neu, 4))

    # ---- A4: attention circuits in the Fourier basis ----
    # OV circuit per head: OV_h = W_O_h @ W_V_h ; M_OV = W_out @ OV_total @ E.T
    Wq = Wqkv[0:128]; Wk = Wqkv[128:256]; Wv = Wqkv[256:384]
    OV_total = torch.zeros(128, 128, dtype=torch.float64)
    qk_per_head = []
    for h in range(heads):
        sl = slice(h * hd, (h + 1) * hd)
        OV_total += Wo[:, sl] @ Wv[sl, :]
        # QK scores: query '=' at pos 2 vs keys t at pos 0 (a) and pos 1 (b)
        hq = E_eq + pos[2]
        q = Wq[sl] @ hq
        # score vs token t at position j: q . (Wk_h (E[t]+pos[j])) / sqrt(32)
        for j in (0, 1):
            keys = (E + pos[j]) @ Wk[sl].T  # (113, 32)
            sc = keys @ q / math.sqrt(hd)   # (113,)
            fsc = torch.fft.rfft(sc)
            e = (fsc.real ** 2 + fsc.imag ** 2)[1:]
            qk_per_head.append({"head": h, "pos": j,
                                "top_freq": int(torch.argmax(e).item()) + 1,
                                "top_frac": round((e.max() / e.sum()).item(), 4)})
    M_OV = Wout @ OV_total @ E.T  # (113, 113): [candidate c, token t]
    # 2D Fourier: energy where freq_c + freq_t == 0 (mod 113) -> diagonal
    F2 = torch.fft.fft2(M_OV)
    E2 = (F2.real ** 2 + F2.imag ** 2)
    diag_energy = {}
    for k in range(1, P // 2 + 1):
        # (freq_c = k, freq_t = P-k) and (freq_c = P-k, freq_t = k)
        diag_energy[k] = (E2[k, P - k].item() + E2[P - k, k].item())
    tot2 = E2[1:, 1:].sum().item()
    diag_tot = sum(diag_energy.values())
    # null: random OV circuit (random W_O, W_V same shapes/stds)
    diag_null = 0.0
    for s in range(5):
        Wr = random_like(Wo, seed=4000 + s)
        Vr = random_like(Wv, seed=4100 + s)
        Mr = Wout @ (Wr @ Vr) @ E.T
        Fr = torch.fft.fft2(Mr)
        Er = (Fr.real ** 2 + Fr.imag ** 2)
        diag_null = max(diag_null,
                        sum(Er[k, P - k].item() + Er[P - k, k].item()
                            for k in range(1, P // 2 + 1)) / Er[1:, 1:].sum().item())
    res["A4_attention_circuits"] = {
        "ov_diag_energy_frac": round(diag_tot / tot2, 4),
        "ov_diag_energy_frac_random_null_max": round(diag_null, 4),
        "ov_diag_per_freq": {str(k): round(v / tot2, 4)
                             for k, v in sorted(diag_energy.items(),
                                                key=lambda kv: -kv[1])[:10]},
        "qk_per_head": qk_per_head,
    }
    print("A4 OV diag energy frac:", round(diag_tot / tot2, 4),
          "random null max:", round(diag_null, 4))
    print("A4 OV top diag freqs:",
          {k: round(v / tot2, 4) for k, v in
           sorted(diag_energy.items(), key=lambda kv: -kv[1])[:6]})
    for q in qk_per_head:
        print("A4 QK head", q["head"], "pos", q["pos"],
              "top freq", q["top_freq"], "frac", q["top_frac"])

    # ---- Translation ----
    F_sig = sig_freqs
    # T0: unit amplitudes
    # T1: amplitudes from OV diagonal (normalised so max = 1)
    ov_amp = {k: diag_energy.get(k, 0.0) for k in F_sig}
    mx = max(ov_amp.values()) if ov_amp and max(ov_amp.values()) > 0 else 1.0
    ov_amp = {k: v / mx for k, v in ov_amp.items()}
    programs = {
        "F": F_sig,
        "T0_unit": {"freqs": F_sig, "amps": {str(k): 1.0 for k in F_sig}},
        "T1_ov": {"freqs": F_sig, "amps": {str(k): round(v, 4) for k, v in ov_amp.items()}},
    }
    res["programs"] = programs
    res["transform"] = args.transform
    res["wall_s"] = round(time.time() - t0, 1)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print("wrote", args.out, "wall", res["wall_s"], "s")

if __name__ == "__main__":
    main()
