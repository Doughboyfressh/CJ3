"""Round 3, Idea 4 (retry) — Weights as heuristic, 3-input version.

The 2-layer multiply-composition donor did NOT grok in 20,000 steps
(test flat at chance ~0.014 the whole run): multiplication mod 113 is
the hard part — the plain-MLP control on parity-mul also memorised
(train 1.0, test 0.0066). This retry fixes the identified cause: a
composition of TWO ADDITIONS, each in the known-grokkable class.

  Donor: 2-layer transformer (d=64) on [a, b, c, '='],
  f(a,b,c) = ((a+b)%113 + c)%113. True program: 9 nodes.
  Layer 1 should compute s=(a+b)%113; layer 2 adds c.
  Cold prior: ridge R^2 of candidate intermediates' Fourier features
  against each layer's hidden state at '='. The weights select among
  ~10 candidates; the blind search has no such information.
  Guided: P1 = ((a+b)%113) as a program; stage 2 enumerates outer
  programs with P1 as a leaf (leaves {P1,a,b,c,0..5,113}, up to size 5);
  compose and verify 100% vs the donor on ALL 1,442,897 triples.
  Blind: warm enumeration extended to size 9 over {a,b,c,0..5,113},
  streaming with signature dedup, 15-minute budget; count candidates.
  Nulls: shuffled donor (cold analysis must find nothing; blind must fail).

Training: 30% of all triples as train (430k), wd=1.0, lr=1e-3, batch 512,
up to 20k steps, eval every 500 on a fixed 8,939-triple test sample,
early stop at test >= 0.999. Partial checkpoints every eval (resume-safe).
"""
import json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)
sys.path.insert(0, "/home/hatch/workspace/pi-eat-weights-novel-2")
sys.path.insert(0, "/home/hatch/workspace/pi-eat-weights-prototype")
from eat import ev as dsl_ev, fmt as dsl_fmt, n_nodes as dsl_nodes  # noqa: E402

NOVEL2 = "/home/hatch/workspace/pi-eat-weights-novel-2"
P = 113
SIG = (5, 7, 11, 14, 21, 37, 38, 46)
NTRIP = P ** 3  # 1,442,897


class Block(nn.Module):
    def __init__(self, d, heads, mult=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln1 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, mult * d), nn.ReLU(),
                                 nn.Linear(mult * d, d))
        self.ln2 = nn.LayerNorm(d)

    def forward(self, h):
        h = self.ln1(h + self.attn(h, h, h, need_weights=False)[0])
        h = self.ln2(h + self.mlp(h))
        return h


class TwoLayer3(nn.Module):
    def __init__(self, p=113, d=64, heads=4, layers=2):
        super().__init__()
        self.p = p
        self.tok = nn.Embedding(p + 1, d)
        self.pos = nn.Embedding(4, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.out = nn.Linear(d, p)

    def forward(self, x):
        h = self.tok(x) + self.pos(torch.arange(4, device=x.device))
        for blk in self.blocks:
            h = blk(h)
        return self.out(h[:, -1, :])

    def hidden_states(self, x):
        h = self.tok(x) + self.pos(torch.arange(4, device=x.device))
        hs = []
        for blk in self.blocks:
            h = blk(h)
            hs.append(h)
        return hs


def ev3(expr, A, B, C):
    """3-input DSL evaluator (a, b, c); % by zero is defined as 0."""
    if expr[0] == "leaf":
        v = expr[1]
        if v == "a":
            return A
        if v == "b":
            return B
        if v == "c":
            return C
        return np.full_like(A, v)
    op, l, r = expr
    L, R = ev3(l, A, B, C), ev3(r, A, B, C)
    if op == "+":
        return L + R
    if op == "-":
        return L - R
    if op == "*":
        return L * R
    out = np.zeros_like(L)
    nz = R != 0
    out[nz] = L[nz] % R[nz]
    return out


def substitute(expr, P1_expr):
    """Replace ('leaf','P1') in expr with P1_expr (recursively)."""
    if expr[0] == "leaf":
        return P1_expr if expr[1] == "P1" else expr
    op, x, y = expr
    return (op, substitute(x, P1_expr), substitute(y, P1_expr))


def all_triples():
    a = torch.arange(P).repeat_interleave(P * P)
    b = torch.arange(P).repeat_interleave(P).repeat(P)
    c = torch.arange(P).repeat(P * P)
    return a, b, c


def fourier_feats(t, freqs=SIG):
    cols = []
    for k in freqs:
        w = 2 * math.pi * k * t.double() / P
        cols.append(torch.cos(w)); cols.append(torch.sin(w))
    return torch.stack(cols, dim=1)


def ridge_r2(H, Y):
    X = torch.cat([torch.ones(len(H), 1, dtype=torch.float64), H.double()], dim=1)
    sol = torch.linalg.lstsq(X, Y.double()).solution
    fit = X @ sol
    ss_res = ((Y.double() - fit) ** 2).sum(0)
    ss_tot = ((Y.double() - Y.double().mean(0, keepdim=True)) ** 2).sum(0)
    return 1 - ss_res / ss_tot.clamp_min(1e-12)


CANDIDATES = [
    ("a", lambda a, b, c: a),
    ("b", lambda a, b, c: b),
    ("c", lambda a, b, c: c),
    ("(a+b)%113", lambda a, b, c: (a + b) % P),
    ("(a+c)%113", lambda a, b, c: (a + c) % P),
    ("(b+c)%113", lambda a, b, c: (b + c) % P),
    ("(a-b)%113", lambda a, b, c: (a - b) % P),
    ("((a+b)%113+c)%113", lambda a, b, c: (((a + b) % P) + c) % P),
    ("((a+c)%113+b)%113", lambda a, b, c: (((a + c) % P) + b) % P),
    ("(a+b+c)%113", lambda a, b, c: (a + b + c) % P),
]


def train_3(a_all, b_all, c_all, y_all, tr_idx, te_sample, steps=20000,
            eval_every=500, seed=0, d=64, tag="prior3"):
    torch.manual_seed(seed)
    model = TwoLayer3(d=d)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1.0)
    partial = f"{NOVEL2}/donor_3in_partial_{tag}.pt"
    start_step = 0
    if os.path.exists(partial):
        pk = torch.load(partial, map_location="cpu", weights_only=False)
        model.load_state_dict(pk["state"])
        start_step = pk["step"]
        print(f"  [3in] resuming from partial checkpoint at step {start_step} "
              f"(test {pk['test']:.4f})", flush=True)

    def xy(idx):
        return torch.stack([a_all[idx], b_all[idx], c_all[idx],
                            torch.full_like(a_all[idx], P)], dim=1)

    def acc(idx):
        model.eval()
        with torch.no_grad():
            outs = []
            for i in range(0, len(idx), 4096):
                outs.append(model(xy(idx[i:i+4096])).argmax(-1))
            return (torch.cat(outs) == y_all[idx]).float().mean().item()

    t0 = time.time()
    for step in range(start_step + 1, steps + 1):
        model.train()
        idx = tr_idx[torch.randint(0, len(tr_idx), (512,))]
        opt.zero_grad()
        loss = F.cross_entropy(model(xy(idx)), y_all[idx])
        loss.backward(); opt.step()
        if step % eval_every == 0 or step == 1:
            te = acc(te_sample)
            print(f"  [3in] step {step} loss {loss.item():.4f} test {te:.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
            torch.save({"state": model.state_dict(), "step": step, "test": te}, partial)
            if te >= 0.999:
                print(f"  [3in] GROKKED at step {step}", flush=True)
                return model, step, te
    return model, steps, acc(te_sample)


def cold_analysis(model, a_all, b_all, c_all, sample_idx):
    """Ridge R^2 of each candidate's Fourier features vs each layer's hidden
    state at '=', on a sample of triples (50k)."""
    model.eval()
    with torch.no_grad():
        hs = []
        for i in range(0, len(sample_idx), 4096):
            idx = sample_idx[i:i+4096]
            x = torch.stack([a_all[idx], b_all[idx], c_all[idx],
                             torch.full_like(a_all[idx], P)], dim=1)
            layers = model.hidden_states(x)
            hs.append([h[:, -1, :] for h in layers])
        H = [torch.cat([h[l] for h in hs]) for l in range(len(hs[0]))]
    a, b, c = a_all[sample_idx], b_all[sample_idx], c_all[sample_idx]
    res = {}
    for li, Hl in enumerate(H):
        res[li] = {}
        for name, fn in CANDIDATES:
            e = fn(a, b, c)
            r2 = ridge_r2(Hl, fourier_feats(e))
            res[li][name] = round(r2.median().item(), 4)
    return res


def stage2_with_leaf(P1_all, A_all, B_all, C_all, Y_all, tr_idx):
    """Enumerate outer programs over leaves {P1,a,b,c,0..5,113}, sizes 1,3,5.
    Returns (winner, tried). Winner must match 100% on the train split."""
    A_tr = A_all[tr_idx.numpy()]; B_tr = B_all[tr_idx.numpy()]
    C_tr = C_all[tr_idx.numpy()]; Y_tr = Y_all[tr_idx.numpy()]
    P1_tr = P1_all[tr_idx.numpy()]
    Ap, Bp, Cp, Yp, P1p = (A_tr[:200], B_tr[:200], C_tr[:200], Y_tr[:200],
                           P1_tr[:200])

    def ev2(expr, A, B, C, P1v):
        if expr[0] == "leaf":
            if expr[1] == "a":
                return A
            if expr[1] == "b":
                return B
            if expr[1] == "c":
                return C
            if expr[1] == "P1":
                return P1v
            return np.full_like(A, expr[1])
        op, x, y = expr
        xv, yv = ev2(x, A, B, C, P1v), ev2(y, A, B, C, P1v)
        if op == "+":
            return xv + yv
        if op == "-":
            return xv - yv
        if op == "*":
            return xv * yv
        return np.where(yv == 0, 0, xv % yv)

    leaves = ([("leaf", "P1"), ("leaf", "a"), ("leaf", "b"), ("leaf", "c")]
              + [("leaf", v) for v in (0, 1, 2, 3, 4, 5, P)])
    by_size = {1: []}
    seen = set()
    for e in leaves:
        sig = ev2(e, Ap, Bp, Cp, P1p).tobytes()
        if sig in seen:
            continue
        seen.add(sig)
        by_size[1].append(e)
    tried = 0
    for size in (1, 3, 5):
        if size > 1:
            cands, seen_s = [], set()
            for sx in (1, 3):
                sy = size - 1 - sx
                if sy < 1 or sy not in by_size:
                    continue
                for x in by_size[sx]:
                    for y in by_size[sy]:
                        for op in ("+", "-", "*", "%"):
                            cands.append((op, x, y))
            by_size[size] = []
            for e in cands:
                sig = ev2(e, Ap, Bp, Cp, P1p).tobytes()
                if sig in seen_s:
                    continue
                seen_s.add(sig)
                by_size[size].append(e)
        for e in by_size[size]:
            tried += 1
            if float((ev2(e, Ap, Bp, Cp, P1p) == Yp).mean()) == 1.0:
                if bool((ev2(e, A_tr, B_tr, C_tr, P1_tr) == Y_tr).all()):
                    return e, tried
    return None, tried


def blind_search3(A_all, B_all, C_all, Y_all, tr_idx, budget_s=900):
    """Warm enumeration over {a,b,c,0..5,113} to size 9, streaming with
    on-the-fly signature dedup. Returns (winner, tried, found). Time-boxed."""
    A_tr = A_all[tr_idx.numpy()]; B_tr = B_all[tr_idx.numpy()]
    C_tr = C_all[tr_idx.numpy()]; Y_tr = Y_all[tr_idx.numpy()]
    Ap, Bp, Cp, Yp = A_tr[:200], B_tr[:200], C_tr[:200], Y_tr[:200]
    t_start = time.time()
    leaves = ([("leaf", "a"), ("leaf", "b"), ("leaf", "c")]
              + [("leaf", v) for v in (0, 1, 2, 3, 4, 5, P)])

    def ev3(expr, A, B, C):
        if expr[0] == "leaf":
            if expr[1] == "a":
                return A
            if expr[1] == "b":
                return B
            if expr[1] == "c":
                return C
            return np.full_like(A, expr[1])
        op, x, y = expr
        xv, yv = ev3(x, A, B, C), ev3(y, A, B, C)
        if op == "+":
            return xv + yv
        if op == "-":
            return xv - yv
        if op == "*":
            return xv * yv
        return np.where(yv == 0, 0, xv % yv)

    by_size = {1: []}
    seen = set()
    for e in leaves:
        sig = ev3(e, Ap, Bp, Cp).tobytes()
        if sig in seen:
            continue
        seen.add(sig)
        by_size[1].append(e)
    tried = 0

    def test_size(size):
        nonlocal tried
        for e in by_size[size]:
            tried += 1
            if float((ev3(e, Ap, Bp, Cp) == Yp).mean()) == 1.0:
                if bool((ev3(e, A_tr, B_tr, C_tr) == Y_tr).all()):
                    return e
            if tried % 50000 == 0 and time.time() - t_start > budget_s:
                return "TIMEOUT"
        return None

    for size in (1, 3, 5, 7, 9):
        if size > 1:
            by_size[size] = []
            seen_s = set()
            pairs = [(sx, size - 1 - sx) for sx in (1, 3, 5, 7)
                     if 1 <= size - 1 - sx <= 7 and sx in by_size
                     and (size - 1 - sx) in by_size]
            for sx, sy in pairs:
                for x in by_size[sx]:
                    for y in by_size[sy]:
                        for op in ("+", "-", "*", "%"):
                            e = (op, x, y)
                            sig = ev3(e, Ap, Bp, Cp).tobytes()
                            if sig in seen_s:
                                continue
                            seen_s.add(sig)
                            by_size[size].append(e)
                            if time.time() - t_start > budget_s:
                                return None, tried, False
        r = test_size(size)
        if r == "TIMEOUT":
            return None, tried, False
        if r is not None:
            return r, tried, True
        if time.time() - t_start > budget_s:
            return None, tried, False
    return None, tried, False


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ntrain", type=int, default=30000,
                    help="train-set size (default 30000; the 430k run could "
                         "not memorise, so no circuit ever formed)")
    ap.add_argument("--tag", default="prior3",
                    help="output JSON tag (default prior3)")
    args = ap.parse_args()
    t0 = time.time()
    a_all, b_all, c_all = all_triples()
    y_all = (((a_all + b_all) % P) + c_all) % P
    torch.manual_seed(999)
    perm = torch.randperm(NTRIP)
    tr_idx = perm[:args.ntrain]
    te_pool = perm[args.ntrain:]
    te_sample = te_pool[:8939]
    out_path = f"{NOVEL2}/j4_{args.tag}.json"

    print("== train 2-layer 3-input donor on ((a+b)%113+c)%113 ==", flush=True)
    model, steps, te = train_3(a_all, b_all, c_all, y_all, tr_idx, te_sample,
                               tag=args.tag)
    out = {"donor": {"steps": steps, "test": te, "task": "((a+b)%113+c)%113",
                     "ntrain": args.ntrain}}
    torch.save({"state": model.state_dict(), "p": P, "d": 64,
                "train_idx": tr_idx, "te_sample": te_sample, "test": te},
               f"{NOVEL2}/donor_3in_{args.tag}.pt")
    json.dump(out, open(out_path, "w"), indent=1)
    if te < 0.999:
        print("3-input donor did not grok. Idea 4 stops at the prerequisite.", flush=True)
        out["wall_s"] = time.time() - t0
        json.dump(out, open(out_path, "w"), indent=1)
        return out

    # donor predictions on ALL triples (the behaviour to eat)
    A_all = a_all.numpy().astype(np.int64)
    B_all = b_all.numpy().astype(np.int64)
    C_all = c_all.numpy().astype(np.int64)
    model.eval()
    with torch.no_grad():
        preds = []
        for i in range(0, len(a_all), 8192):
            x = torch.stack([a_all[i:i+8192], b_all[i:i+8192], c_all[i:i+8192],
                             torch.full_like(a_all[i:i+8192], P)], dim=1)
            preds.append(model(x).argmax(-1))
        donor_pred = torch.cat(preds)
    Y_all = donor_pred.numpy().astype(np.int64)
    print(f"  donor vs truth on all triples: "
          f"{(donor_pred == y_all).float().mean().item():.4f}", flush=True)

    print("== cold analysis ==", flush=True)
    sample_idx = te_pool[:50000]
    ca = cold_analysis(model, a_all, b_all, c_all, sample_idx)
    for li, d in ca.items():
        top = sorted(d.items(), key=lambda kv: -kv[1])[:4]
        print(f"  layer {li}: " + ", ".join(f"{k}={v}" for k, v in top), flush=True)
    out["cold_analysis"] = ca
    l0 = ca[0]
    inter_name = max((k for k in l0 if k != "((a+b)%113+c)%113"),
                     key=lambda k: l0[k])
    out["intermediate"] = {"name": inter_name, "layer0_r2": l0[inter_name]}
    print(f"  intermediate identified: {inter_name} (layer-0 R2 {l0[inter_name]})", flush=True)
    json.dump(out, open(out_path, "w"), indent=1)

    print("== guided search ==", flush=True)
    NAME_TO_EXPR = {
        "(a+b)%113": ("%", ("+", ("leaf", "a"), ("leaf", "b")), ("leaf", P)),
        "(a+c)%113": ("%", ("+", ("leaf", "a"), ("leaf", "c")), ("leaf", P)),
        "(b+c)%113": ("%", ("+", ("leaf", "b"), ("leaf", "c")), ("leaf", P)),
        "(a-b)%113": ("%", ("-", ("leaf", "a"), ("leaf", "b")), ("leaf", P)),
        "a": ("leaf", "a"), "b": ("leaf", "b"), "c": ("leaf", "c"),
    }
    P1_expr = NAME_TO_EXPR.get(inter_name)
    if P1_expr is None:
        out["guided"] = {"intermediate": inter_name, "status": "no DSL form"}
        print(f"  intermediate {inter_name} has no DSL form.", flush=True)
    else:
        # P1 is a function of (a,b); evaluate with the 2-input ev on (a,b)
        P1_all = dsl_ev(P1_expr, A_all, B_all)
        winner2, tried2 = stage2_with_leaf(P1_all, A_all, B_all, C_all, Y_all, tr_idx)
        held2 = None
        if winner2 is not None:
            # compose: substitute P1_expr for the P1 leaf and evaluate on all triples
            comp = ev3(substitute(winner2, P1_expr), A_all, B_all, C_all)
            held2 = float((comp == Y_all).mean())
        out["guided"] = {"intermediate": inter_name, "stage2_tried": tried2,
                         "outer_program": dsl_fmt(winner2) if winner2 else None,
                         "composed_vs_donor_all": held2,
                         "total_nodes": (dsl_nodes(P1_expr) + dsl_nodes(winner2)
                                         if winner2 else None)}
        print(f"  guided: outer {dsl_fmt(winner2) if winner2 else None} "
              f"tried {tried2} composed vs donor (all triples) {held2}", flush=True)
    json.dump(out, open(out_path, "w"), indent=1)

    print("== blind search (size 9, 15-min budget) ==", flush=True)
    bw, btried, bfound = blind_search3(A_all, B_all, C_all, Y_all, tr_idx, budget_s=900)
    out["blind"] = {"winner": dsl_fmt(bw) if bw else None, "tried": btried,
                    "found": bfound}
    print(f"  blind: winner {dsl_fmt(bw) if bw else None} tried {btried} "
          f"found {bfound}", flush=True)
    json.dump(out, open(out_path, "w"), indent=1)

    print("== null: shuffled 3-input donor ==", flush=True)
    sd = {k: v.clone() for k, v in model.state_dict().items()}
    g = torch.Generator().manual_seed(7)
    for k in sd:
        if sd[k].dtype.is_floating_point:
            sd[k] = sd[k].flatten()[torch.randperm(sd[k].numel(), generator=g)].reshape(sd[k].shape)
    msh = TwoLayer3(d=64)
    msh.load_state_dict(sd)
    msh.eval()
    ca_n = cold_analysis(msh, a_all, b_all, c_all, sample_idx)
    out["null_cold_analysis"] = ca_n
    for li, d in ca_n.items():
        top = sorted(d.items(), key=lambda kv: -kv[1])[:3]
        print(f"  null layer {li}: " + ", ".join(f"{k}={v}" for k, v in top), flush=True)
    with torch.no_grad():
        preds = []
        for i in range(0, len(a_all), 8192):
            x = torch.stack([a_all[i:i+8192], b_all[i:i+8192], c_all[i:i+8192],
                             torch.full_like(a_all[i:i+8192], P)], dim=1)
            preds.append(msh(x).argmax(-1))
        Yn = torch.cat(preds).numpy().astype(np.int64)
    bwn, btrn, bfndn = blind_search3(A_all, B_all, C_all, Yn, tr_idx, budget_s=120)
    out["null_blind"] = {"winner": dsl_fmt(bwn) if bwn else None, "tried": btrn,
                         "found": bfndn}
    print(f"  null blind: winner {dsl_fmt(bwn) if bwn else None} tried {btrn} "
          f"found {bfndn}", flush=True)

    out["wall_s"] = time.time() - t0
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"Idea 4 (3-input) done in {out['wall_s']:.0f}s", flush=True)
    return out


if __name__ == "__main__":
    main()
