"""Idea 1 verification — the ONLY script that runs the donor model.

Compares, against the donor's own predictions on all 12,769 pairs:
  (a) staged exact-z logits (replication check — must be 100%)
  (b) each fitted Fourier model's logits (the symbolic program)
Nulls: same for random / shuffled donors (their "donor" is the same
architecture with random/shuffled weights; the model is instantiated from
the checkpoint, so predictions are that donor's).
"""
import json, math, sys, time
import torch

torch.set_num_threads(2)
sys.path.insert(0, "/home/hatch/workspace/pi-eat-weights-novel")
sys.path.insert(0, "/home/hatch/workspace/pi-eat-weights-prototype")
sys.path.insert(0, "/home/hatch/workspace/pi-eat-weights-cold")
from i1_sym import all_pairs, load_sd, staged_h1_z, logits_from_z, fourier_design, P  # noqa: E402
from train_donor import TinyTransformer  # noqa: E402

BASE = "/home/hatch/workspace/pi-eat-weights-prototype"
NOVEL = "/home/hatch/workspace/pi-eat-weights-novel"


def donor_predict(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = TinyTransformer(ck["p"], d=ck["d"], heads=ck["heads"])
    model.load_state_dict(ck["state"])
    model.eval()
    a, b = all_pairs()
    preds = []
    with torch.no_grad():
        for i in range(0, len(a), 4096):
            x = torch.stack([a[i:i+4096], b[i:i+4096],
                             torch.full_like(a[i:i+4096], ck["p"])], dim=1)
            preds.append(model(x).argmax(-1))
    return torch.cat(preds)


def verify(tag, donor_path):
    t0 = time.time()
    sd = load_sd(donor_path)
    a, b = all_pairs()
    s = (a + b) % P
    pred = donor_predict(donor_path)
    h1, Z = staged_h1_z(sd, a, b)
    exact = logits_from_z(sd, h1, Z)
    exact_match = (exact.argmax(-1) == pred).float().mean().item()
    coef = torch.load(f"{NOVEL}/i1_{tag}_coef.pt", map_location="cpu",
                      weights_only=False)
    summ = json.load(open(f"{NOVEL}/i1_{tag}.json"))
    res = {"tag": tag, "staged_exact_vs_donor": exact_match, "models": {}}
    for name, c in coef.items():
        mode = summ["models"][name]["mode"]
        freqs = summ["models"][name]["n_freqs"]
        freq_list = list(range(1, 57)) if freqs == 56 else [5, 7, 11, 14, 21, 37, 38, 46]
        X = fourier_design(s, a, b, freq_list, mode)
        fit = X @ c
        logits = logits_from_z(sd, h1, fit)
        m = (logits.argmax(-1) == pred).float().mean().item()
        res["models"][name] = {"argmax_vs_donor": m}
        print(f"[{tag}] {name}: symbolic program vs donor argmax {m:.4f}", flush=True)
    res["wall_s"] = time.time() - t0
    json.dump(res, open(f"{NOVEL}/i1_{tag}_verify.json", "w"), indent=1)
    print(f"[{tag}] staged exact vs donor {exact_match:.4f} in {res['wall_s']:.1f}s",
          flush=True)


if __name__ == "__main__":
    verify("grok", f"{BASE}/donor_grok.pt")
    verify("random", f"{BASE}/donor_random.pt")
    verify("shuffled", f"{BASE}/donor_shuffled.pt")
