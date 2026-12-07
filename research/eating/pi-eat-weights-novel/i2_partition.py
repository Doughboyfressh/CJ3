"""Idea 2 — Eat the mask partition.

Idea 1 found the mask predicates are APPROXIMATELY separable Fourier
functions of (a,b) (R^2 0.97, sign 0.96) but not exactly, and the fitted
program reaches 0.9995, not 1.0000. Idea 2 measures the partition itself:
the joint structure of the 512 mask bits across the 12,769 inputs.

Measurements:
  (a) Region count and size distribution: how many distinct joint masks,
      and how many inputs share a region.
  (b) Unit redundancy: cluster the 512 units by mask-pattern similarity.
      If the 512 predicates collapse into few distinct types, the partition
      compresses beyond Idea 1's per-unit count.
  (c) Decision power of mask bits: greedy forward selection of mask bits
      whose JOINT pattern predicts the output s=(a+b)%113 (lookup on the
      selected bits). Accuracy vs k, and the resulting table size vs the
      12,769-entry lookup. This measures whether the partition's decision
      structure compresses. (Mask bits alone, no magnitudes: the magnitudes
      live in the linear maps / weights, stated as a limit.)
  (d) Cross-check with Idea 1: do units in the same cluster share the
      same dominant Fourier frequency (from i1 R^2 fits)?

Derivation uses weights + input indices only (staged pass). Donor outputs
are used only to label regions by their true s for measurement (c) — the
partition itself (a,b) is derived from weights alone.
Nulls: random / shuffled donors, same pipeline.
"""
import json, math, time
import numpy as np
import torch

torch.set_num_threads(2)
import sys
sys.path.insert(0, "/home/hatch/workspace/pi-eat-weights-novel")
sys.path.insert(0, "/home/hatch/workspace/pi-eat-weights-cold")
from i1_sym import all_pairs, load_sd, staged_h1_z, P  # noqa: E402

BASE = "/home/hatch/workspace/pi-eat-weights-prototype"
NOVEL = "/home/hatch/workspace/pi-eat-weights-novel"


def mask_matrix(sd):
    a, b = all_pairs()
    _, Z = staged_h1_z(sd, a, b)
    return (Z.numpy() > 0)  # (12769, 512) bool


def distinct_masks(M):
    packed = np.packbits(M, axis=1)
    _, inv, counts = np.unique(packed, axis=0, return_inverse=True,
                               return_counts=True)
    return inv, counts


def unit_clustering(M, thresh=0.10):
    """Greedy clustering of the 512 unit columns by Hamming fraction."""
    X = M.astype(np.float64)  # (N,512)
    n = X.shape[0]
    ones = X.sum(0)  # (512,)
    co = X.T @ X     # (512,512) co-occurrence
    ham = (ones[:, None] + ones[None, :] - 2 * co) / n
    np.fill_diagonal(ham, 0.0)
    assigned = np.zeros(512, dtype=bool)
    clusters = []
    for _ in range(512):
        if assigned.all():
            break
        seed = int(np.where(~assigned)[0][0])
        members = [seed]
        assigned[seed] = True
        # absorb every unassigned unit within thresh of ANY member (single-link)
        changed = True
        while changed:
            changed = False
            for j in np.where(~assigned)[0]:
                if min(ham[j, m] for m in members) < thresh:
                    members.append(int(j)); assigned[j] = True; changed = True
        clusters.append(members)
    sizes = sorted((len(c) for c in clusters), reverse=True)
    return {"n_clusters": len(clusters), "sizes_top10": sizes[:10],
            "singletons": sum(1 for s in sizes if s == 1),
            "largest": sizes[0] if sizes else 0}


def mutual_info_bits(M, s, p=P):
    """MI(bit; s) per unit, in bits. s in 0..112."""
    N = len(s)
    out = np.zeros(M.shape[1])
    ps = np.bincount(s, minlength=p) / N
    Hs = -(ps[ps > 0] * np.log2(ps[ps > 0])).sum()
    for h in range(M.shape[1]):
        col = M[:, h]
        joint = np.zeros((2, p))
        np.add.at(joint, (col.astype(int), s), 1)
        joint /= N
        pb = joint.sum(1, keepdims=True)
        MI = 0.0
        nz = joint > 0
        MI = (joint[nz] * np.log2(joint[nz] / (pb * ps)[nz])).sum()
        out[h] = MI
    return out, Hs


def greedy_bits_lookup(M, s, mi, max_k=12, cand_top=50):
    """Greedy forward selection of mask bits; lookup on joint pattern ->
    majority s. Returns accuracy per k and the table size (distinct patterns)."""
    N = len(s)
    cand = list(np.argsort(-mi)[:cand_top])
    chosen = []
    code = np.zeros(N, dtype=np.int64)  # pattern code, bits appended
    res = []
    for k in range(1, max_k + 1):
        best = None
        for j in cand:
            if j in chosen:
                continue
            c2 = (code << 1) | M[:, j].astype(np.int64)
            _, inv, counts = np.unique(c2, return_inverse=True, return_counts=True)
            # per-pattern majority label, vectorised via (pattern,label) counts
            key = inv * 113 + s
            kk, cc = np.unique(key, return_counts=True)
            best_per = np.zeros(len(counts), dtype=np.int64)
            pat = kk // 113
            np.maximum.at(best_per, pat, cc)
            acc = best_per.sum() / N
            if best is None or acc > best[0]:
                best = (acc, j, len(counts))
        acc, j, npat = best
        chosen.append(j)
        code = (code << 1) | M[:, j].astype(np.int64)
        res.append({"k": k, "acc": float(acc), "n_patterns": int(npat),
                    "unit": int(j), "mi": float(mi[j])})
        print(f"    k={k} acc {acc:.4f} patterns {npat} unit {j} (MI {mi[j]:.3f})",
              flush=True)
    return res


def run(tag, donor_path):
    t0 = time.time()
    sd = load_sd(donor_path)
    a, b = all_pairs()
    s = ((a + b) % P).numpy()
    M = mask_matrix(sd)
    inv, counts = distinct_masks(M)
    n_regions = len(counts)
    cl10 = unit_clustering(M, 0.10)
    cl05 = unit_clustering(M, 0.05)
    mi, Hs = mutual_info_bits(M, s)
    print(f"[{tag}] regions {n_regions} (max size {counts.max()}, "
          f"singletons {int((counts == 1).sum())}) | clusters@0.10: "
          f"{cl10['n_clusters']} (largest {cl10['largest']}, singletons "
          f"{cl10['singletons']}) | H(s) {Hs:.3f} bits, top MI {mi.max():.3f}",
          flush=True)
    print(f"[{tag}] greedy bit selection:", flush=True)
    greedy = greedy_bits_lookup(M, s, mi)
    out = {"tag": tag, "n_regions": int(n_regions),
           "region_size_max": int(counts.max()),
           "region_singletons": int((counts == 1).sum()),
           "clusters_0.10": cl10, "clusters_0.05": cl05,
           "mi_max": float(mi.max()), "mi_median": float(np.median(mi)),
           "H_s_bits": float(Hs), "greedy": greedy,
           "wall_s": time.time() - t0}
    json.dump(out, open(f"{NOVEL}/i2_{tag}.json", "w"), indent=1)
    np.save(f"{NOVEL}/i2_{tag}_mask.npy", M)
    print(f"[{tag}] done in {out['wall_s']:.1f}s", flush=True)
    return out


if __name__ == "__main__":
    run("grok", f"{BASE}/donor_grok.pt")
    run("random", f"{BASE}/donor_random.pt")
    run("shuffled", f"{BASE}/donor_shuffled.pt")
