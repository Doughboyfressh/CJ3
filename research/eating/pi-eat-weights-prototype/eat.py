"""Warm probe-to-program: induce a program reproducing a donor's behaviour.

Pipeline (route A from the eating-llm-weights research):
  1. Probe the donor exhaustively on all (a,b) pairs of mod P.
  2. Search a small arithmetic DSL for a program matching the donor on an
     induction-train probe split (stand-in for Pi's brute-force search).
  3. Verify the winner on 100% of HELD-OUT probes (program vs donor).
  4. Compare the winner's size to a lookup table (memorisation).

DSL: leaves {a, b} U {0,1,2,3,4,5,P}; binary ops {+, -, *, %}.
  % by zero is defined as 0 (a fixed DSL semantics, noted in the report).
  Expressions are enumerated by AST node count (size 1,3,5,7), deduplicated
  by their evaluated signature on a small filter probe set, and tested
  first on a 24-probe filter, then survivors on the full train split.

Usage:
  python3 eat.py --donor donor_grok.pt --tag grok
  python3 eat.py --donor donor_random.pt --tag random
  python3 eat.py --donor donor_shuffled.pt --tag shuffled
  python3 eat.py --donor donor_memorised.pt --tag memorised
"""
import argparse, json, sys, time
import numpy as np

# torch is imported lazily inside load_donor: the search itself is pure numpy,
# so the search logic can be unit-tested without loading torch.

CONSTS = [0, 1, 2, 3, 4, 5]  # P (the modulus) is appended per-run: it is the
# domain's modulus, visible in the probe inputs (a,b in 0..P-1). Small ints generic.

def load_donor(path):
    import torch
    sys.path.insert(0, ".")
    from train_donor import TinyTransformer, TinyMLP
    ck = torch.load(path, map_location="cpu", weights_only=False)
    p = ck["p"]
    if ck["arch"] == "transformer":
        model = TinyTransformer(p, d=ck["d"], heads=ck["heads"])
    else:
        model = TinyMLP(p, hidden=ck["hidden"])
    model.load_state_dict(ck["state"])
    model.eval()
    return model, ck

def probe_all(model, ck):
    """Donor predictions on every (a,b) pair. Returns pred (P*P,) int array."""
    import torch
    p = ck["p"]
    a = torch.arange(p).repeat_interleave(p)
    b = torch.arange(p).repeat(p)
    with torch.no_grad():
        preds = []
        for i in range(0, len(a), 4096):
            chunk_a, chunk_b = a[i:i+4096], b[i:i+4096]
            if ck["arch"] == "transformer":
                x = torch.stack([chunk_a, chunk_b, torch.full_like(chunk_a, p)], dim=1)
            else:
                x = torch.stack([chunk_a, chunk_b], dim=1)
            preds.append(model(x).argmax(-1))
    return torch.cat(preds).numpy().astype(np.int64), a.numpy(), b.numpy()

# ---- expression representation ----
# An expression is a tuple: ('leaf', value) where value is 'a'/'b'/int,
# or (op, left, right) with op in '+-*%'. Evaluated on numpy int64 arrays.

def ev(expr, A, B):
    if expr[0] == "leaf":
        v = expr[1]
        if v == "a":
            return A
        if v == "b":
            return B
        return np.full_like(A, v)
    op, l, r = expr
    L, R = ev(l, A, B), ev(r, A, B)
    if op == "+":
        return L + R
    if op == "-":
        return L - R
    if op == "*":
        return L * R
    # '%' with zero divisor defined as 0
    out = np.zeros_like(L)
    nz = R != 0
    out[nz] = L[nz] % R[nz]
    return out

def fmt(expr):
    if expr[0] == "leaf":
        return str(expr[1])
    op, l, r = expr
    return f"({fmt(l)} {op} {fmt(r)})"

def n_nodes(expr):
    if expr[0] == "leaf":
        return 1
    return 1 + n_nodes(expr[1]) + n_nodes(expr[2])

def search(A_tr, B_tr, Y_tr, p, max_size=7, probe_n=200, verbose=True):
    """Enumerate DSL expressions by size; return (winner, tried, best_match, best_expr).

    One probe set of `probe_n` train probes serves both for dedup (two
    expressions agreeing on 200 probes are treated as the same behaviour
    class) and as the filter (100% on these 200 to survive to the full
    train test). A random candidate matches 200/200 by chance with
    probability ~113^-200, so survivors are genuine.
    """
    leaves = ([("leaf", "a"), ("leaf", "b")]
              + [("leaf", c) for c in CONSTS] + [("leaf", p)])
    # probe set: first `probe_n` of the train split (fixed order)
    Ap, Bp, Yp = A_tr[:probe_n], B_tr[:probe_n], Y_tr[:probe_n]
    tried = 0
    best_match, best_expr = -1.0, None
    # by_size[s] = list of expressions, deduplicated by probe signature
    by_size = {1: []}
    seen = set()
    for e in leaves:
        sig = ev(e, Ap, Bp).tobytes()
        if sig in seen:
            continue
        seen.add(sig)
        by_size[1].append(e)
    for size in (1, 3, 5, 7):
        if size > max_size:
            break
        if size > 1:
            cands = []
            seen_s = set()
            for sx in (1, 3, 5):
                sy = size - 1 - sx
                if sy < 1 or sy not in by_size or sx not in by_size:
                    continue
                for x in by_size[sx]:
                    for y in by_size[sy]:
                        for op in ("+", "-", "*", "%"):
                            cands.append((op, x, y))
            by_size[size] = []
            for e in cands:
                sig = ev(e, Ap, Bp).tobytes()
                if sig in seen_s:
                    continue
                seen_s.add(sig)
                by_size[size].append(e)
        # test this size on the probe set, then survivors on the full train split
        survivors = []
        for e in by_size[size]:
            tried += 1
            out_p = ev(e, Ap, Bp)
            m = float((out_p == Yp).mean())
            if m > best_match:
                best_match, best_expr = m, e
            if m == 1.0:
                survivors.append(e)
        if verbose:
            print(f"  size {size}: {len(by_size[size])} distinct candidates, "
                  f"{len(survivors)} probe survivors, tried so far {tried}",
                  flush=True)
        for e in survivors:
            out = ev(e, A_tr, B_tr)
            if bool((out == Y_tr).all()):
                return e, tried, best_match, best_expr
    return None, tried, best_match, best_expr

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--train-probes", type=int, default=2000)
    ap.add_argument("--probe-n", type=int, default=200)
    ap.add_argument("--max-size", type=int, default=7)
    ap.add_argument("--induce-on", choices=["all", "donor-train"],
                    default="all",
                    help="all: induction train sampled from every pair (route A as "
                    "specified); donor-train: induction train sampled only from "
                    "pairs the donor was trained on, held-out = donor's test pairs")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    t0 = time.time()
    model, ck = load_donor(args.donor)
    p = ck["p"]
    pred, A, B = probe_all(model, ck)
    truth = (A + B) % p
    donor_acc = float((pred == truth).mean())
    rng = np.random.default_rng(args.seed)
    n = len(A)
    if args.induce_on == "donor-train":
        tr_pool = ck["train_idx"].numpy()
        ho_pool = ck["test_idx"].numpy()
        tr_idx = rng.choice(tr_pool, size=min(args.train_probes, len(tr_pool)),
                            replace=False)
        ho_idx = ho_pool
    else:
        perm = rng.permutation(n)
        tr_idx, ho_idx = perm[:args.train_probes], perm[args.train_probes:]
    A_tr, B_tr, Y_tr = A[tr_idx], B[tr_idx], pred[tr_idx]
    A_ho, B_ho, Y_ho = A[ho_idx], B[ho_idx], pred[ho_idx]
    print(f"[{args.tag}] donor {args.donor} arch={ck['arch']} p={p} "
          f"donor-vs-truth acc {donor_acc:.4f} on all {n} pairs", flush=True)
    print(f"[{args.tag}] induction train {len(tr_idx)} probes, held-out {len(ho_idx)}",
          flush=True)
    winner, tried, best_match, best_expr = search(A_tr, B_tr, Y_tr, p,
                                                  max_size=args.max_size,
                                                  probe_n=args.probe_n)
    summary = {"tag": args.tag, "donor": args.donor, "arch": ck["arch"], "p": p,
               "induce_on": args.induce_on,
               "donor_acc_vs_truth": donor_acc, "n_pairs": n,
               "n_train_probes": len(tr_idx), "n_heldout": len(ho_idx),
               "candidates_tried": tried, "best_train_match": best_match,
               "wall_s": round(time.time() - t0, 1)}
    if winner is None:
        print(f"[{args.tag}] NO PROGRAM FOUND up to size {args.max_size}. "
              f"Best candidate train match: {best_match:.4f} "
              f"({fmt(best_expr) if best_expr else None})", flush=True)
        summary["winner"] = None
        summary["heldout_match"] = None
        summary["best_expr"] = fmt(best_expr) if best_expr else None
    else:
        w = fmt(winner)
        wn = n_nodes(winner)
        out_ho = ev(winner, A_ho, B_ho)
        ho_match = float((out_ho == Y_ho).mean())
        # lookup-table size: one entry per pair, in the same "nodes" spirit
        # a table entry is (a, b, y): ~3 leaves per entry
        lookup_entries = n
        print(f"[{args.tag}] WINNER {w} size {wn} nodes, candidates tried {tried}",
              flush=True)
        print(f"[{args.tag}] held-out program-vs-donor match: "
              f"{ho_match:.4f} ({int((out_ho == Y_ho).sum())}/{len(ho_idx)})",
              flush=True)
        print(f"[{args.tag}] compression: program {wn} nodes vs lookup table "
              f"{lookup_entries} entries (~{3 * lookup_entries} nodes)",
              flush=True)
        summary["winner"] = w
        summary["winner_nodes"] = wn
        summary["heldout_match"] = ho_match
        summary["lookup_entries"] = lookup_entries
    out_path = f"summary_{args.tag}.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[{args.tag}] wrote {out_path} wall {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
