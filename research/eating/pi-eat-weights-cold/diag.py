"""Diagnostic: what are the donor's TRUE logit amplitudes per frequency?

Warm measurement (uses donor outputs) used ONLY to diagnose the cold
extraction: it tells us what amplitudes the cold OV analysis should have
recovered, and whether the donor's logits depend on (a,b) only through
s = (a+b) % 113 (a clean Fourier machine) or on a and b separately.

Method: for each pair, s = (a+b)%113. Group logits by s, average over pairs
with the same s -> L_s[c]. Then average over s of L_s[c] shifted by s:
h[d] = mean over (s,c) with d=(s-c)%113 of L_s[c]. DFT of h gives the true
per-frequency amplitudes (cosine = even part, sine = odd part).
"""
import json, math
import numpy as np
import torch

torch.set_num_threads(2)
from model import load_donor

P = 113
DONOR = "/home/hatch/workspace/pi-eat-weights-prototype/donor_grok.pt"


def main():
    model, _ = load_donor(DONOR)
    a = np.repeat(np.arange(P), P)
    b = np.tile(np.arange(P), P)
    x = torch.stack([torch.from_numpy(a), torch.from_numpy(b),
                     torch.full_like(torch.from_numpy(a), P)], dim=1)
    with torch.no_grad():
        L = torch.cat([model(x[i:i + 4096]) for i in range(0, len(x), 4096)]).numpy().astype(np.float64)
    s = (a + b) % P
    # does L depend only on s and c? variance across pairs with same (s,c)
    # (each (s,c) has exactly 113 pairs (a,b) with a+b=s mod 113... no: for
    # fixed s, a ranges 0..112 and b=(s-a)%113, so 113 pairs per s.)
    Ls = np.zeros((P, P))
    within_var = []
    for sv in range(P):
        m = s == sv
        Ls[sv] = L[m].mean(axis=0)
        within_var.append(L[m].var(axis=0).mean())
    print(f"within-s logit variance (mean over s,c): {np.mean(within_var):.4f} "
          f"(logit scale ~ {np.abs(L).mean():.2f})")
    # h[d]: mean logit when (s-c)%113 == d
    h = np.zeros(P)
    for d in range(P):
        vals = []
        for sv in range(P):
            vals.append(Ls[sv, (sv - d) % P])
        h[d] = np.mean(vals)
    print("h[d] (mean logit by (s-c) mod 113):",
          [round(v, 2) for v in h[:8]], "...")
    Fh = np.fft.rfft(h)
    amp = np.abs(Fh[1:]) / P * 2  # cosine amplitude per frequency
    phase = np.angle(Fh[1:])
    tot = amp.sum()
    print("true logit amplitudes (top 10 by amp):")
    for k in np.argsort(-amp)[:10]:
        print(f"  freq {k+1:3d} amp {amp[k]:.4f} frac {amp[k]/tot:.4f} "
              f"phase {phase[k]:+.2f}")
    # sine content: odd part of h
    odd = (h - h[::-1]) / 2
    print(f"odd (sine) energy frac of h: {(odd**2).sum()/ (h**2).sum():.4f}")
    # compare with cold amplitudes
    with open("programs.json") as f:
        prog = json.load(f)
    F = prog["programs"]["F"]
    t1 = prog["programs"]["T1_ov"]["amps"]
    a1 = prog["A1_embedding_fourier"]
    print("freq | true_amp_frac | OV_amp | embed_energy_frac")
    for k in sorted(set(list(range(1, 57)))):
        if k in F or amp[k - 1] / tot > 0.02:
            print(f"  {k:3d} | {amp[k-1]/tot:.4f} | "
                  f"{t1.get(str(k), 0.0):.4f} | "
                  f"{a1['top_energies_frac'][a1['top_freqs'].index(k)] if k in a1['top_freqs'] else 0.0:.4f}")
    # T1 logit correlation (amplitudes from OV)
    def logit_corr(L1, L2):
        c1 = L1 - L1.mean(-1, keepdim=True)
        c2 = L2 - L2.mean(-1, keepdim=True)
        return ((c1 * c2).sum(-1) / (c1.norm(dim=-1) * c2.norm(dim=-1))).mean().item()
    sv = (a + b).astype(np.float64)
    c = np.arange(P, dtype=np.float64)
    Lt = torch.from_numpy(L)
    for name, freqs, amps in [
            ("T0 unit", F, [1.0] * len(F)),
            ("T1 OV", F, [t1[str(k)] for k in F]),
            ("TRUE amps", list(range(1, 57)), [amp[k - 1] for k in range(1, 57)])]:
        sc = np.zeros((len(a), P))
        for k, A in zip(freqs, amps):
            w = 2 * math.pi * k / P
            sc += A * (np.cos(w * sv)[:, None] * np.cos(w * c)[None, :]
                       + np.sin(w * sv)[:, None] * np.sin(w * c)[None, :])
        print(f"{name} logit corr vs donor: {logit_corr(torch.from_numpy(sc), Lt):.4f}")


if __name__ == "__main__":
    main()
