"""WARM VERIFICATION ONLY. This is the only script that runs the donor.

Reads extracted programs from programs.json (and null variants), runs the
donor on all 12,769 mod-113 pairs, and reports exact match rates.
The extraction itself never saw any donor output: every probe is held-out
from the extraction's point of view.

Programs are Fourier-form:
  P(a,b) = argmax_c sum_{k in F} A_k cos(2 pi k (a+b-c) / 113)
Baselines:
  all-freq   all 56 frequencies, unit amps (exact delta -> 100% vs truth)
  random-freq 8 random frequencies, unit amps (does the extracted F matter?)
"""
import json, math, time
import numpy as np
import torch

torch.set_num_threads(2)
from model import load_donor

P = 113
DONOR = "/home/hatch/workspace/pi-eat-weights-prototype/donor_grok.pt"


def fourier_program(a, b, freqs, amps):
    """a, b: int arrays (N,). Returns predicted c (N,) via Fourier argmax."""
    s = (a + b).astype(np.float64)  # 0..224
    c = np.arange(P, dtype=np.float64)  # (113,)
    # cos(2 pi k (s-c)/P) = cos(2 pi k s/P)cos(2 pi k c/P) + sin sin
    score = np.zeros((len(a), P))
    for k, amp in zip(freqs, amps):
        w = 2 * math.pi * k / P
        score += amp * (np.cos(w * s)[:, None] * np.cos(w * c)[None, :]
                        + np.sin(w * s)[:, None] * np.sin(w * c)[None, :])
    return score.argmax(axis=1)


def donor_preds(model):
    a = np.repeat(np.arange(P), P)
    b = np.tile(np.arange(P), P)
    x = torch.stack([torch.from_numpy(a), torch.from_numpy(b),
                     torch.full_like(torch.from_numpy(a), P)], dim=1)
    with torch.no_grad():
        outs = []
        for i in range(0, len(x), 4096):
            outs.append(model(x[i:i + 4096]).argmax(-1))
    return torch.cat(outs).numpy(), a, b


def main():
    t0 = time.time()
    with open("programs.json") as f:
        prog = json.load(f)
    model, _ = load_donor(DONOR)
    pred, a, b = donor_preds(model)
    truth = (a + b) % P
    print(f"donor vs truth: {(pred == truth).mean():.4f} ({(pred == truth).sum()}/{len(truth)})")

    def check(name, freqs, amps):
        p = fourier_program(a, b, freqs, amps)
        vs_donor = (p == pred).mean()
        vs_truth = (p == truth).mean()
        print(f"{name:28s} vs donor {vs_donor:.4f} ({(p == pred).sum()}/{len(pred)})"
              f"  vs truth {vs_truth:.4f}")
        return vs_donor

    F = prog["programs"]["F"]
    check("T0 unit amps, F from weights", F, [1.0] * len(F))
    t1 = prog["programs"]["T1_ov"]
    check("T1 OV amps, F from weights", t1["freqs"],
          [t1["amps"][str(k)] for k in t1["freqs"]])
    check("ALL-FREQ baseline (exact delta)", list(range(1, 57)), [1.0] * 56)

    rng = np.random.default_rng(0)
    for trial in range(3):
        rf = sorted(rng.choice(range(1, 57), size=len(F), replace=False).tolist())
        check(f"random-freq baseline #{trial} {rf}", rf, [1.0] * len(rf))

    # null extractions, verified against the TRUE donor
    for tag in ("shuffle-ov", "random"):
        try:
            with open(f"programs_{tag}.json") as f:
                np_prog = json.load(f)
        except FileNotFoundError:
            print(f"{tag}: no programs file, skipping")
            continue
        Fp = np_prog["programs"]["F"]
        if not Fp:
            print(f"{tag}: extraction abstained (no frequencies above null)")
            continue
        check(f"{tag} T0 unit amps", Fp, [1.0] * len(Fp))
        t1p = np_prog["programs"]["T1_ov"]
        check(f"{tag} T1 OV amps", t1p["freqs"],
              [t1p["amps"][str(k)] for k in t1p["freqs"]])
    print("verify wall", round(time.time() - t0, 1), "s")

    # ---- Phase 2: circuit reconstruction (weights only, no model.forward) ----
    print("--- circuit reconstruction ---")
    import circuit as circ
    ck = torch.load(DONOR, map_location="cpu")
    sd = {k: v.double() for k, v in ck["state"].items()}
    at = torch.from_numpy(a)
    bt = torch.from_numpy(b)
    with torch.no_grad():
        full_logits = torch.cat(
            [circ.reconstruct_logits(sd, at[i:i + 4096], bt[i:i + 4096], use_mlp=True)
             for i in range(0, len(at), 4096)])
        attn_logits = torch.cat(
            [circ.reconstruct_logits(sd, at[i:i + 4096], bt[i:i + 4096], use_mlp=False)
             for i in range(0, len(at), 4096)])
    # donor logits for comparison
    with torch.no_grad():
        x = torch.stack([at, bt, torch.full_like(at, P)], dim=1)
        dlog = torch.cat([model(x[i:i + 4096]) for i in range(0, len(x), 4096)]).double()
    full_match = (full_logits.argmax(-1).numpy() == pred).mean()
    full_maxdiff = (full_logits - dlog).abs().max().item()
    print(f"replication (full, use_mlp=True) vs donor argmax: {full_match:.4f}  "
          f"max |logit diff|: {full_maxdiff:.2e}")
    attn_match = (attn_logits.argmax(-1).numpy() == pred).mean()
    print(f"ATTENTION-ONLY (MLP ablated) vs donor argmax: {attn_match:.4f} "
          f"({(attn_logits.argmax(-1).numpy() == pred).sum()}/{len(pred)})")
    # logit correlation: how much of the donor's logit vector does attention-only explain?
    def logit_corr(L1, L2):
        c1 = L1 - L1.mean(-1, keepdim=True)
        c2 = L2 - L2.mean(-1, keepdim=True)
        return ((c1 * c2).sum(-1) / (c1.norm(dim=-1) * c2.norm(dim=-1))).mean().item()
    print(f"attention-only logit corr vs donor: {logit_corr(attn_logits, dlog):.4f}")
    # Fourier program logit correlation (diagnostic: does the Fourier form
    # capture the donor's logits, not just the argmax?)
    F = prog["programs"]["F"]
    s = (a + b).astype(np.float64)
    c = np.arange(P, dtype=np.float64)
    fscore = np.zeros((len(a), P))
    for k in F:
        w = 2 * math.pi * k / P
        fscore += (np.cos(w * s)[:, None] * np.cos(w * c)[None, :]
                   + np.sin(w * s)[:, None] * np.sin(w * c)[None, :])
    print(f"Fourier T0 logit corr vs donor: "
          f"{logit_corr(torch.from_numpy(fscore), dlog):.4f}")
    rng = np.random.default_rng(0)
    rf = sorted(rng.choice(range(1, 57), size=len(F), replace=False).tolist())
    rscore = np.zeros((len(a), P))
    for k in rf:
        w = 2 * math.pi * k / P
        rscore += (np.cos(w * s)[:, None] * np.cos(w * c)[None, :]
                   + np.sin(w * s)[:, None] * np.sin(w * c)[None, :])
    print(f"random-freq logit corr vs donor: "
          f"{logit_corr(torch.from_numpy(rscore), dlog):.4f}")
    print("circuit wall", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
