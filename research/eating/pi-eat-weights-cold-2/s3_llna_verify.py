"""Step 3a — WARM verification for the LLNA check only.

Loads the mod-113 donor and scores the linearised-LayerNorm logits from
s3_llna.py: argmax match and logit correlation per variant. LLNA holds (per
Huang et al.) iff match > 90% after linearising LayerNorm; Pi's bar is
100%. Also reports the match of the linearised model on the donor's own
training distribution — there is no train/test split here, all 12,769 pairs
are the donor's domain.
"""
import json, sys
import numpy as np
import torch

torch.set_num_threads(2)
sys.path.insert(0, "/home/hatch/workspace/pi-eat-weights-cold")
from model import load_donor

P = 113
DONOR = "/home/hatch/workspace/pi-eat-weights-prototype/donor_grok.pt"


def logit_corr(L1, L2):
    c1 = L1 - L1.mean(axis=-1, keepdims=True)
    c2 = L2 - L2.mean(axis=-1, keepdims=True)
    return float(((c1 * c2).sum(-1) /
                  (np.linalg.norm(c1, axis=-1) * np.linalg.norm(c2, axis=-1))).mean())


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--llna", default="/home/hatch/workspace/pi-eat-weights-cold-2/s3_llna.json")
    ap.add_argument("--out", default="/home/hatch/workspace/pi-eat-weights-cold-2/s3_llna_verify.json")
    args = ap.parse_args()
    llna = json.load(open(args.llna))
    model, _ = load_donor(DONOR)
    a = np.repeat(np.arange(P), P)
    b = np.tile(np.arange(P), P)
    x = torch.stack([torch.from_numpy(a), torch.from_numpy(b),
                     torch.full_like(torch.from_numpy(a), P)], dim=1)
    with torch.no_grad():
        L_true = torch.cat([model(x[i:i + 4096]) for i in range(0, len(x), 4096)]
                           ).numpy().astype(np.float64)
    res = {"donor": DONOR, "sig1": llna["sig1"], "sig2": llna["sig2"],
           "llna_threshold_paper": 0.90, "pi_bar": 1.0}
    for name in ["scalar", "per_position"]:
        L = np.array(llna[f"logits_{name}"])
        res[f"match_{name}"] = float((L.argmax(-1) == L_true.argmax(-1)).mean())
        res[f"logit_corr_{name}"] = logit_corr(L, L_true)
        print(f"LLNA {name}: argmax match {res[f'match_{name}']:.4f} "
              f"(paper threshold 0.90, Pi bar 1.00) logit corr "
              f"{res[f'logit_corr_{name}']:.4f}")
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print("wrote", args.out)

if __name__ == "__main__":
    main()
