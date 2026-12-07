"""Idea 1 control: constant-mask baseline.

Replaces z_h with its per-unit MEAN (a constant, no (a,b) dependence) and
measures argmax vs the donor. This is the floor the Fourier fit must beat:
if the fitted program only matches the constant-mask baseline, the Fourier
structure adds nothing. Run AFTER i1_verify.py; uses the donor model.
"""
import json, sys
import torch

torch.set_num_threads(2)
sys.path.insert(0, "/home/hatch/workspace/pi-eat-weights-novel")
sys.path.insert(0, "/home/hatch/workspace/pi-eat-weights-prototype")
sys.path.insert(0, "/home/hatch/workspace/pi-eat-weights-cold")
from i1_sym import all_pairs, load_sd, staged_h1_z, logits_from_z  # noqa: E402
from i1_verify import donor_predict  # noqa: E402

BASE = "/home/hatch/workspace/pi-eat-weights-prototype"
NOVEL = "/home/hatch/workspace/pi-eat-weights-novel"


def control(tag, donor_path):
    sd = load_sd(donor_path)
    a, b = all_pairs()
    pred = donor_predict(donor_path)
    h1, Z = staged_h1_z(sd, a, b)
    z_mean = Z.mean(0, keepdim=True).expand_as(Z)
    logits = logits_from_z(sd, h1, z_mean)
    m = (logits.argmax(-1) == pred).float().mean().item()
    # also: how often does the constant-mask program output the donor's
    # modal token? (the near-constant-output artifact)
    modal = torch.bincount(pred, minlength=113).argmax().item()
    modal_frac = (pred == modal).float().mean().item()
    print(f"[{tag}] constant-mask argmax vs donor {m:.4f} | donor modal "
          f"token {modal} ({modal_frac:.3f})", flush=True)
    return {"tag": tag, "constant_mask_argmax_vs_donor": m,
            "donor_modal_token": modal, "donor_modal_frac": modal_frac}


if __name__ == "__main__":
    out = {}
    for tag in ("grok", "random", "shuffled"):
        out[tag] = control(tag, f"{BASE}/donor_{tag}.pt")
    json.dump(out, open(f"{NOVEL}/i1_control.json", "w"), indent=1)
