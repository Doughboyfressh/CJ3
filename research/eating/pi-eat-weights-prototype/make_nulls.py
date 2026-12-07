"""Build the null-control donors from the grokked donor (no training).

  random:   same architecture, freshly random-initialised weights.
  shuffled: the grokked donor's weights, entries shuffled within each tensor
            (same multiset of values, all structure destroyed).

Usage:
  python3 make_nulls.py --donor donor_grok.pt
"""
import argparse, torch, sys
sys.path.insert(0, ".")
from train_donor import TinyTransformer, TinyMLP  # noqa: E402

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", required=True)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    ck = torch.load(args.donor, map_location="cpu", weights_only=False)
    p = ck["p"]
    if ck["arch"] == "transformer":
        def build():
            return TinyTransformer(p, d=ck["d"], heads=ck["heads"])
    else:
        def build():
            return TinyMLP(p, hidden=ck["hidden"])

    # random donor
    torch.manual_seed(args.seed)
    m = build()
    torch.save({"state": m.state_dict(), "arch": ck["arch"], "p": p,
                "d": ck["d"], "heads": ck["heads"], "hidden": ck["hidden"],
                "train_frac": ck["train_frac"], "wd": None, "lr": None,
                "seed": args.seed, "train_acc": None, "test_acc": None,
                "steps": 0, "train_idx": ck["train_idx"],
                "test_idx": ck["test_idx"]}, "donor_random.pt")
    print("wrote donor_random.pt (fresh random init, seed %d)" % args.seed)

    # shuffled donor: same values, shuffled within each tensor
    g = torch.Generator().manual_seed(args.seed + 1)
    state = {k: v.flatten()[torch.randperm(v.numel(), generator=g)].reshape(v.shape)
             for k, v in ck["state"].items()}
    torch.save({"state": state, "arch": ck["arch"], "p": p,
                "d": ck["d"], "heads": ck["heads"], "hidden": ck["hidden"],
                "train_frac": ck["train_frac"], "wd": None, "lr": None,
                "seed": args.seed + 1, "train_acc": None, "test_acc": None,
                "steps": 0, "train_idx": ck["train_idx"],
                "test_idx": ck["test_idx"]}, "donor_shuffled.pt")
    print("wrote donor_shuffled.pt (groked weights shuffled within tensors)")

if __name__ == "__main__":
    main()
