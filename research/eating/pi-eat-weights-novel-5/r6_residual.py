"""Round 6 residual diagnosis — structure of the ~0.08% of patches
where the patched output does not follow p2(v, c).

Questions:
  (1) In residual cases, is the patched output the ORIGINAL (unpatched)
      output (patch ignored — layer 2 read a/b directly), the
      destination donor's output D(v,0,c), or something else?
  (2) Does the residual concentrate on particular v, c, or s_orig?
  (3) Does it overlap the donor's own errors (at the target or at the
      destination)?
"""
import json

import numpy as np

import r6_common as R


def main():
    patched = np.load("r6_patched_grid.npy")      # (113, 12769)
    unpatched = np.load("r6_unpatched.npy")       # (12769,)
    a, b, c, s = R.canonical_targets()
    V = np.arange(R.P)[:, None]
    S = s[None, :]
    Cc = c[None, :]
    pred = (V + Cc) % R.P
    resid = patched != pred
    print(f"residual patches: {resid.sum()} / {resid.size} "
          f"= {resid.mean():.6f}")
    # (1) what does the patched output equal in residual cases?
    orig = unpatched[None, :]
    dest = unpatched[V * R.P + Cc]
    is_orig = resid & (patched == orig)
    is_dest = resid & (patched == dest)
    is_other = resid & (patched != orig) & (patched != dest)
    print(f"  residual == original (patch ignored): {is_orig.sum()}")
    print(f"  residual == destination donor output: {is_dest.sum()}")
    print(f"  residual == neither: {is_other.sum()}")
    # (2) concentration by v / c / s
    for name, axis in (("v", 1), ("c", 0), ("s", 0)):
        pass
    # residual rate by forced v (mean over targets)
    by_v = resid.mean(axis=1)
    print(f"  residual rate by v: min {by_v.min():.5f} max {by_v.max():.5f} "
          f"mean {by_v.mean():.5f}")
    print(f"  worst v: {int(np.argmax(by_v))} ({by_v.max():.5f}), "
          f"best v: {int(np.argmin(by_v))} ({by_v.min():.5f})")
    # residual rate by c (mean over v) — need per-target c
    by_c = np.zeros(R.P)
    for cc in range(R.P):
        by_c[cc] = resid[:, c == cc].mean()
    print(f"  residual rate by c: min {by_c.min():.5f} max {by_c.max():.5f}")
    print(f"  worst c: {int(np.argmax(by_c))} ({by_c.max():.5f})")
    by_s = np.zeros(R.P)
    for ss in range(R.P):
        by_s[ss] = resid[:, s == ss].mean()
    print(f"  residual rate by s_orig: min {by_s.min():.5f} "
          f"max {by_s.max():.5f}")
    print(f"  worst s_orig: {int(np.argmax(by_s))} ({by_s.max():.5f})")
    # (3) overlap with donor errors
    dest_err = (dest != pred)  # destination donor output wrong vs p2
    tgt_err = (orig != ((S + Cc) % R.P))
    print(f"  residual where destination donor wrong: "
          f"{int((resid & dest_err).sum())} of {int(dest_err.sum())} "
          f"destination errors")
    print(f"  residual where target donor wrong: "
          f"{int((resid & tgt_err).sum())} of {int(tgt_err.sum())} "
          f"target errors")
    # self-patches (v == s): residual rate there?
    self_mask = (V == S)
    print(f"  self-patch residual: {int((resid & self_mask).sum())} / "
          f"{int(self_mask.sum())} = "
          f"{(resid & self_mask).sum() / self_mask.sum():.6f}")
    print(f"  nonself residual: {int((resid & ~self_mask).sum())} / "
          f"{int((~self_mask).sum())} = "
          f"{(resid & ~self_mask).sum() / (~self_mask).sum():.6f}")
    out = {
        "residual_total": int(resid.sum()),
        "residual_rate": float(resid.mean()),
        "residual_eq_original": int(is_orig.sum()),
        "residual_eq_destination": int(is_dest.sum()),
        "residual_eq_neither": int(is_other.sum()),
        "residual_by_v_max": float(by_v.max()),
        "residual_by_v_min": float(by_v.min()),
        "residual_by_c_max": float(by_c.max()),
        "residual_by_s_max": float(by_s.max()),
        "residual_where_dest_wrong": int((resid & dest_err).sum()),
        "n_dest_wrong": int(dest_err.sum()),
        "residual_where_target_wrong": int((resid & tgt_err).sum()),
        "n_target_wrong": int(tgt_err.sum()),
        "self_patch_residual_rate": float(
            (resid & self_mask).sum() / self_mask.sum()),
        "nonself_residual_rate": float(
            (resid & ~self_mask).sum() / (~self_mask).sum()),
    }
    with open("r6_residual.json", "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
