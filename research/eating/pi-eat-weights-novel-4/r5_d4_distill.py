"""Round 5 Direction 4 — distill the probe itself (second angle).

If the oracle route fails, try reading the probe: train a small
interpretable model (decision tree) on the probe's input-output
behaviour over hidden states (H1 -> s) and see whether THAT is
readable as a program. No sklearn on this host, so CART is implemented
here in numpy (greedy Gini splits, best-first growth to a leaf cap).

Also included: the small-MLP distillation is the capacity sweep in
Direction 1 (a hidden-8/16 probe still decoding s would mean the
representation is low-dimensional and simple); this script
cross-references it and reports the tree numbers.
"""
import json
import time

import numpy as np
import torch

import r5_common as C

t0 = time.time()
res = {}
logf = open("r5_d4.log", "w")


def log(msg):
    print(msg, flush=True)
    logf.write(msg + "\n")
    logf.flush()


def gini(hist):
    n = hist.sum()
    if n == 0:
        return 0.0
    p = hist / n
    return 1.0 - float(np.sum(p * p))


class Node:
    __slots__ = ("idx", "depth", "value", "feature", "threshold",
                 "left", "right", "gain", "best")

    def __init__(self, idx, depth):
        self.idx = idx
        self.depth = depth
        self.value = None
        self.feature = None
        self.threshold = None
        self.left = None
        self.right = None
        self.gain = 0.0
        self.best = None  # cached best split (feature, threshold, gain)


def best_split(X, y, idx, n_classes=113, n_thresh=5, min_leaf=50):
    """Best (feature, threshold, gain) for node idx, or None."""
    y_node = y[idx]
    hist_tot = np.bincount(y_node, minlength=n_classes).astype(np.float64)
    n = len(idx)
    base = gini(hist_tot)
    best = None
    X_node = X[idx]
    for j in range(X.shape[1]):
        col = X_node[:, j]
        qs = np.quantile(col, np.linspace(0.15, 0.85, n_thresh))
        for t in np.unique(qs):
            left = col <= t
            nl = int(left.sum())
            nr = n - nl
            if nl < min_leaf or nr < min_leaf:
                continue
            hl = np.bincount(y_node[left], minlength=n_classes).astype(np.float64)
            hr = hist_tot - hl
            gain = base - (nl / n) * gini(hl) - (nr / n) * gini(hr)
            if best is None or gain > best[2]:
                best = (j, float(t), float(gain))
    return best


def grow_tree(X, y, max_leaves=31, min_leaf=50, n_classes=113):
    """Best-first CART. Each leaf caches its best split at creation, so
    the total split evaluations are O(leaves), not O(leaves^2).
    Returns (root, n_leaves, features_used)."""
    n = len(y)
    root = Node(np.arange(n), 0)
    root.value = int(np.bincount(y, minlength=n_classes).argmax())
    root.best = best_split(X, y, root.idx, n_classes=n_classes,
                           min_leaf=min_leaf)
    leaves = [root]
    while len(leaves) < max_leaves:
        # pick the leaf with the best cached split
        best_leaf = None
        for lf in leaves:
            if lf.best is not None and lf.best[2] > 0 and (
                    best_leaf is None or lf.best[2] > best_leaf.best[2]):
                best_leaf = lf
        if best_leaf is None:
            break
        j, t, gain = best_leaf.best
        col = X[best_leaf.idx, j]
        left_mask = col <= t
        li = best_leaf.idx[left_mask]
        ri = best_leaf.idx[~left_mask]
        best_leaf.feature = j
        best_leaf.threshold = t
        best_leaf.gain = gain
        best_leaf.left = Node(li, best_leaf.depth + 1)
        best_leaf.right = Node(ri, best_leaf.depth + 1)
        for ch in (best_leaf.left, best_leaf.right):
            ch.value = int(np.bincount(y[ch.idx],
                                       minlength=n_classes).argmax())
            if len(ch.idx) >= 2 * min_leaf:
                ch.best = best_split(X, y, ch.idx, n_classes=n_classes,
                                     min_leaf=min_leaf)
        leaves.remove(best_leaf)
        leaves.extend([best_leaf.left, best_leaf.right])
    feats = set()

    def walk(nd):
        if nd.feature is not None:
            feats.add(nd.feature)
            walk(nd.left)
            walk(nd.right)
    walk(root)
    return root, len(leaves), feats


def predict(root, X):
    out = np.empty(len(X), dtype=np.int64)
    for i, x in enumerate(X):
        nd = root
        while nd.feature is not None:
            nd = nd.left if x[nd.feature] <= nd.threshold else nd.right
        out[i] = nd.value
    return out


def tree_depth(root):
    if root.feature is None:
        return 0
    return 1 + max(tree_depth(root.left), tree_depth(root.right))


two, ck = C.load_s2()
a, b, c = C.triples(20000, seed=555)
s = (a.numpy() + b.numpy()) % C.P
H1 = C.H1_two(two, a, b, c).astype(np.float32)
rng = np.random.default_rng(0)
perm = rng.permutation(len(s))
tr, te = perm[:10000], perm[10000:]
log(f"[tree] H1 {H1.shape}, train {len(tr)} test {len(te)}")

res["tree_sweep"] = {}
root127 = None
for max_leaves in (7, 15, 31, 63, 127):
    t_tree = time.time()
    root, n_leaves, feats = grow_tree(H1[tr], s[tr], max_leaves=max_leaves,
                                      min_leaf=50)
    if max_leaves == 127:
        root127 = root
    pred_te = predict(root, H1[te])
    acc_te = float(np.mean(pred_te == s[te]))
    res["tree_sweep"][max_leaves] = {
        "leaves": n_leaves, "depth": tree_depth(root),
        "heldout_acc": acc_te, "n_features_used": len(feats),
        "wall_s": time.time() - t_tree}
    log(f"[tree] max_leaves {max_leaves}: leaves {n_leaves} depth "
        f"{tree_depth(root)} held-out {acc_te:.4f} "
        f"features used {len(feats)} ({time.time()-t_tree:.0f}s)")

# fresh-set evaluation of the largest tree
a2, b2, c2 = C.triples(20000, seed=777)
s2 = (a2.numpy() + b2.numpy()) % C.P
H1_fresh = C.H1_two(two, a2, b2, c2).astype(np.float32)
res["tree_fresh20k_acc_127"] = float(
    np.mean(predict(root127, H1_fresh) == s2))
log(f"[tree] 127-leaf tree fresh-20k acc: "
    f"{res['tree_fresh20k_acc_127']:.4f}")

res["wall_s"] = time.time() - t0
with open("r5_d4.json", "w") as f:
    json.dump(res, f, indent=2)
log(f"[d4] DONE wall {res['wall_s']:.0f}s")
