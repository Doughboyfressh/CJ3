"""Round 3, Idea 4 — Weights as heuristic (cold prior + warm verification).

Neither pure cold nor pure warm: use the weight structure to GUIDE the
probe-to-program search instead of reading it. The cold prior (frequencies,
singular directions, OV-circuit structure) proposes candidate programs;
each candidate is verified by probing the donor exactly as the warm
prototype did. The question: does the cold prior make the warm search
faster, or find programs the blind warm search would not?

Design (the clean version, needs a 2-layer donor):
  Donor: 2-layer transformer (d=64) on the two-step composition
  f(a,b) = (((a+b)%113) * b) % 113. True program: 9 nodes.
  Cold prior: analyse layer 1's hidden states at '=' — the intermediate
  s=(a+b)%113 should be linearly decodable (in the Fourier basis) from
  layer 1 but not from the input; the final output should be decodable
  from layer 2. Ridge R^2 against a small candidate set of sub-expressions
  identifies the intermediate FROM THE WEIGHTS (the weights select among
  ~12 candidates; the blind search has no such information).
  Guided search: stage 1 takes the identified intermediate P1 as a
  program (it is itself a 5-node expression); stage 2 enumerates outer
  programs with P1 as a leaf (leaves {P1,a,b,0..5,113}, up to size 5),
  verified against the donor's outputs. Compose and verify 100% held-out.
  Blind search: the warm prototype's enumeration extended to size 9,
  streaming with signature dedup, 15-minute budget; count candidates.
  Comparison: candidates tried (guided vs blind) and whether the final
  program verifies at 100%.

Nulls: (a) shuffled 2-layer donor — cold analysis must find no decodable
intermediate (R^2 at chance), so the guided search has no prior;
(b) the blind search on the shuffled donor must fail to verify (its
behaviour is near-constant, as in the warm prototype).
"""
import json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)
sys.path.insert(0, "/home/hatch/workspace/pi-eat-weights-novel-2")
sys.path.insert(0, "/home/hatch/workspace/pi-eat-weights-prototype")
from train_donor import all_pairs  # noqa: E402
from eat import ev as dsl_ev, fmt as dsl_fmt, n_nodes as dsl_nodes  # noqa: E402

BASE = "/home/hatch/workspace/pi-eat-weights-prototype"
NOVEL2 = "/home/hatch/workspace/pi-eat-weights-novel-2"
P = 113
SIG = (5, 7, 11, 14, 21, 37, 38, 46)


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


class TwoLayer(nn.Module):
    def __init__(self, p=113, d=64, heads=4, layers=2):
        super().__init__()
        self.p = p
        self.tok = nn.Embedding(p + 1, d)
        self.pos = nn.Embedding(3, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.out = nn.Linear(d, p)

    def forward(self, x):
        h = self.tok(x) + self.pos(torch.arange(3, device=x.device))
        for blk in self.blocks:
            h = blk(h)
        return self.out(h[:, -1, :])

    def hidden_states(self, x):
        """Returns per-layer post-block hidden states at all positions."""
        h = self.tok(x) + self.pos(torch.arange(3, device=x.device))
        hs = []
        for blk in self.blocks:
            h = blk(h)
            hs.append(h)
        return hs


def train_2layer(a_all, b_all, y_all, tr_idx, te_idx, steps=20000,
                 eval_every=500, seed=0, d=64):
    torch.manual_seed(seed)
    model = TwoLayer(d=d)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1.0)
    partial = f"{NOVEL2}/donor_2layer_partial.pt"
    start_step = 0
    if os.path.exists(partial):
        # resume after an interruption (optimizer restarts fresh; noted in report)
        pk = torch.load(partial, map_location="cpu", weights_only=False)
        model.load_state_dict(pk["state"])
        start_step = pk["step"]
        print(f"  [2layer] resuming from partial checkpoint at step {start_step} "
              f"(test {pk['test']:.4f})", flush=True)

    def xy(idx):
        return torch.stack([a_all[idx], b_all[idx],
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
            te = acc(te_idx)
            print(f"  [2layer] step {step} loss {loss.item():.4f} test {te:.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
            torch.save({"state": model.state_dict(), "step": step, "test": te}, partial)
            if te >= 0.999:
                print(f"  [2layer] GROKKED at step {step}", flush=True)
                return model, step, te
    return model, steps, acc(te_idx)


def fourier_feats(t, freqs=SIG):
    """Fourier features of a token vector (N, 2*len(freqs)), no constant."""
    cols = []
    for k in freqs:
        w = 2 * math.pi * k * t.double() / P
        cols.append(torch.cos(w)); cols.append(torch.sin(w))
    return torch.stack(cols, dim=1)


def ridge_r2(H, Y):
    """R^2 of least-squares fit Y ~ [1, H]. H (N,d), Y (N,m). Returns per-column R^2."""
    X = torch.cat([torch.ones(len(H), 1, dtype=torch.float64), H.double()], dim=1)
    sol = torch.linalg.lstsq(X, Y.double()).solution
    fit = X @ sol
    ss_res = ((Y.double() - fit) ** 2).sum(0)
    ss_tot = ((Y.double() - Y.double().mean(0, keepdim=True)) ** 2).sum(0)
    return 1 - ss_res / ss_tot.clamp_min(1e-12)


CANDIDATES = [
    ("a", lambda a, b: a),
    ("b", lambda a, b: b),
    ("(a+b)%113", lambda a, b: (a + b) % P),
    ("(a-b)%113", lambda a, b: (a - b) % P),
    ("(a*b)%113", lambda a, b: (a * b) % P),
    ("(a+b)", lambda a, b: (a + b)),
    ("(a*b)", lambda a, b: (a * b)),
    ("((a+b)%113*b)%113", lambda a, b: (((a + b) % P) * b) % P),
    ("((a+b)%113+b)%113", lambda a, b: (((a + b) % P) + b) % P),
    ("((a-b)%113*b)%113", lambda a, b: (((a - b) % P) * b) % P),
    ("(a+2*b)%113", lambda a, b: (a + 2 * b) % P),
    ("(2*a+b)%113", lambda a, b: (2 * a + b) % P),
]


def cold_analysis(model, a_all, b_all):
    """For each layer's hidden state at '=', ridge R^2 of each candidate
    intermediate's Fourier features. Returns {layer: {name: R^2 median}}."""
    model.eval()
    with torch.no_grad():
        hs = []
        for i in range(0, len(a_all), 4096):
            x = torch.stack([a_all[i:i+4096], b_all[i:i+4096],
                             torch.full_like(a_all[i:i+4096], P)], dim=1)
            layers = model.hidden_states(x)
            hs.append([h[:, -1, :] for h in layers])
        H = [torch.cat([h[l] for h in hs]) for l in range(len(hs[0]))]
    res = {}
    for li, Hl in enumerate(H):
        res[li] = {}
        for name, fn in CANDIDATES:
            e = fn(a_all, b_all)
            F = fourier_feats(e)
            r2 = ridge_r2(Hl, F)
            res[li][name] = round(r2.median().item(), 4)
    return res


def eval_expr(expr, A, B):
    return dsl_ev(expr, A, B)


def main():
    t0 = time.time()
    a_all, b_all = all_pairs(P)
    y_all = (((a_all + b_all) % P) * b_all) % P
    ck = torch.load(f"{BASE}/donor_grok.pt", map_location="cpu", weights_only=False)
    tr_idx, te_idx = ck["train_idx"], ck["test_idx"]

    print("== train 2-layer donor on ((a+b)%113*b)%113 ==", flush=True)
    model, steps, te = train_2layer(a_all, b_all, y_all, tr_idx, te_idx)
    out = {"donor": {"steps": steps, "test": te}}
    torch.save({"state": model.state_dict(), "p": P, "d": 64,
                "train_idx": tr_idx, "test_idx": te_idx, "test": te},
               f"{NOVEL2}/donor_2layer.pt")
    json.dump(out, open(f"{NOVEL2}/j4_prior.json", "w"), indent=1)  # checkpoint
    if te < 0.999:
        print("2-layer donor did not grok. Idea 4 stops at the prerequisite.", flush=True)
        out["wall_s"] = time.time() - t0
        json.dump(out, open(f"{NOVEL2}/j4_prior.json", "w"), indent=1)
        return out

    # donor predictions on all pairs (the behaviour to eat)
    model.eval()
    with torch.no_grad():
        preds = []
        for i in range(0, len(a_all), 4096):
            x = torch.stack([a_all[i:i+4096], b_all[i:i+4096],
                             torch.full_like(a_all[i:i+4096], P)], dim=1)
            preds.append(model(x).argmax(-1))
        donor_pred = torch.cat(preds)
    assert (donor_pred == y_all).float().mean().item() >= 0.999
    Y_all = donor_pred.numpy().astype(np.int64)
    A_all, B_all = a_all.numpy().astype(np.int64), b_all.numpy().astype(np.int64)

    print("== cold analysis: what does each layer compute? ==", flush=True)
    ca = cold_analysis(model, a_all, b_all)
    for li, d in ca.items():
        top = sorted(d.items(), key=lambda kv: -kv[1])[:4]
        print(f"  layer {li}: " + ", ".join(f"{k}={v}" for k, v in top), flush=True)
    out["cold_analysis"] = ca
    # the intermediate: best candidate at layer 0 that is NOT the final answer
    l0 = ca[0]
    inter_name = max((k for k in l0 if k != "((a+b)%113*b)%113"),
                     key=lambda k: l0[k])
    inter_r2 = l0[inter_name]
    out["intermediate"] = {"name": inter_name, "layer0_r2": inter_r2}
    json.dump(out, open(f"{NOVEL2}/j4_prior.json", "w"), indent=1)  # checkpoint
    print(f"  intermediate identified: {inter_name} (layer-0 R2 {inter_r2})", flush=True)

    # ---- guided search ----
    print("== guided search ==", flush=True)
    # general: map candidate name -> DSL expression (the candidate set is fixed).
    NAME_TO_EXPR = {
        "(a+b)%113": ("%", ("+", ("leaf", "a"), ("leaf", "b")), ("leaf", P)),
        "(a-b)%113": ("%", ("-", ("leaf", "a"), ("leaf", "b")), ("leaf", P)),
        "(a*b)%113": ("%", ("*", ("leaf", "a"), ("leaf", "b")), ("leaf", P)),
        "a": ("leaf", "a"), "b": ("leaf", "b"),
    }
    P1_expr = NAME_TO_EXPR.get(inter_name)
    if P1_expr is None:
        print(f"  intermediate {inter_name} has no DSL form; guided search stops.", flush=True)
        out["guided"] = {"intermediate": inter_name, "status": "no DSL form"}
    else:
        P1_all = dsl_ev(P1_expr, A_all, B_all)
        # stage 2: enumerate outer programs with P1 as a leaf
        tried2, winner2 = stage2_with_leaf(P1_all, A_all, B_all, Y_all, tr_idx, te_idx)
        held2 = None
        if winner2 is not None:
            held2 = float((dsl_ev(winner2, A_all, B_all) == Y_all).mean())
        out["guided"] = {"intermediate": inter_name, "stage2_tried": tried2,
                         "outer_program": dsl_fmt(winner2) if winner2 else None,
                         "outer_nodes": dsl_nodes(winner2) if winner2 else None,
                         "composed_vs_donor_all": held2,
                         "total_nodes": (dsl_nodes(P1_expr) + dsl_nodes(winner2)
                                         if winner2 else None)}
        print(f"  guided: outer {dsl_fmt(winner2) if winner2 else None} "
              f"tried {tried2} composed vs donor {held2}", flush=True)
    json.dump(out, open(f"{NOVEL2}/j4_prior.json", "w"), indent=1)  # checkpoint

    # ---- blind search (size 9, streaming, time-boxed) ----
    print("== blind search (size 9, 15-min budget) ==", flush=True)
    bw, btried, bfound = blind_search(A_all, B_all, Y_all, tr_idx, te_idx,
                                      budget_s=900)
    out["blind"] = {"winner": dsl_fmt(bw) if bw else None, "tried": btried,
                    "found": bfound}
    json.dump(out, open(f"{NOVEL2}/j4_prior.json", "w"), indent=1)  # checkpoint
    print(f"  blind: winner {dsl_fmt(bw) if bw else None} tried {btried} "
          f"found {bfound}", flush=True)

    # ---- null: shuffled 2-layer donor ----
    print("== null: shuffled 2-layer donor ==", flush=True)
    sd = {k: v.clone() for k, v in model.state_dict().items()}
    g = torch.Generator().manual_seed(7)
    for k in sd:
        if sd[k].dtype.is_floating_point:
            sd[k] = sd[k].flatten()[torch.randperm(sd[k].numel(), generator=g)].reshape(sd[k].shape)
    msh = TwoLayer(d=64)
    msh.load_state_dict(sd)
    msh.eval()
    ca_n = cold_analysis(msh, a_all, b_all)
    out["null_cold_analysis"] = ca_n
    for li, d in ca_n.items():
        top = sorted(d.items(), key=lambda kv: -kv[1])[:3]
        print(f"  null layer {li}: " + ", ".join(f"{k}={v}" for k, v in top), flush=True)
    # blind search on the shuffled donor's behaviour (short budget: 120 s)
    with torch.no_grad():
        preds = []
        for i in range(0, len(a_all), 4096):
            x = torch.stack([a_all[i:i+4096], b_all[i:i+4096],
                             torch.full_like(a_all[i:i+4096], P)], dim=1)
            preds.append(msh(x).argmax(-1))
        Yn = torch.cat(preds).numpy().astype(np.int64)
    bwn, btrn, bfndn = blind_search(A_all, B_all, Yn, tr_idx, te_idx, budget_s=120)
    out["null_blind"] = {"winner": dsl_fmt(bwn) if bwn else None, "tried": btrn,
                         "found": bfndn}
    print(f"  null blind: winner {dsl_fmt(bwn) if bwn else None} tried {btrn} "
          f"found {bfndn}", flush=True)

    out["wall_s"] = time.time() - t0
    json.dump(out, open(f"{NOVEL2}/j4_prior.json", "w"), indent=1)
    print(f"Idea 4 done in {out['wall_s']:.0f}s", flush=True)
    return out


# ---------- stage-2 search (P1 as a leaf) ----------

def stage2_with_leaf(P1_all, A_all, B_all, Y_all, tr_idx, te_idx):
    """Enumerate expressions over leaves {P1,a,b,0,1,2,3,4,5,113}, sizes 1,3,5.
    P1 is a leaf whose value on pair i is P1_all[i]. Dedup by 200-probe
    signature; survivors must match 100% on the train split; winner must
    match 100% on ALL pairs (checked by caller). Returns (winner, tried)."""
    A_tr, B_tr, Y_tr = A_all[tr_idx.numpy()], B_all[tr_idx.numpy()], Y_all[tr_idx.numpy()]
    P1_tr = P1_all[tr_idx.numpy()]
    Ap, Bp, Yp, P1p = A_tr[:200], B_tr[:200], Y_tr[:200], P1_tr[:200]

    def ev2(expr, A, B, P1v):
        # expr over leaves a, b, P1, consts
        if expr[0] == "leaf":
            if expr[1] == "a":
                return A
            if expr[1] == "b":
                return B
            if expr[1] == "P1":
                return P1v
            return np.full_like(A, expr[1])
        op, x, y = expr
        xv, yv = ev2(x, A, B, P1v), ev2(y, A, B, P1v)
        if op == "+":
            return xv + yv
        if op == "-":
            return xv - yv
        if op == "*":
            return xv * yv
        return np.where(yv == 0, 0, xv % yv)

    leaves = ([("leaf", "P1"), ("leaf", "a"), ("leaf", "b")]
              + [("leaf", c) for c in (0, 1, 2, 3, 4, 5, P)])
    by_size = {1: []}
    seen = set()
    for e in leaves:
        sig = ev2(e, Ap, Bp, P1p).tobytes()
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
                sig = ev2(e, Ap, Bp, P1p).tobytes()
                if sig in seen_s:
                    continue
                seen_s.add(sig)
                by_size[size].append(e)
        for e in by_size[size]:
            tried += 1
            if float((ev2(e, Ap, Bp, P1p) == Yp).mean()) == 1.0:
                if bool((ev2(e, A_tr, B_tr, P1_tr) == Y_tr).all()):
                    return e, tried
    return None, tried


# ---------- blind search (sizes 1,3,5,7,9, streaming) ----------

def blind_search(A_all, B_all, Y_all, tr_idx, te_idx, budget_s=900):
    """Warm prototype's enumeration extended to size 9, streaming generation
    with on-the-fly signature dedup (no materialised candidate list).
    Returns (winner, tried, found). Time-boxed."""
    A_tr, B_tr, Y_tr = A_all[tr_idx.numpy()], B_all[tr_idx.numpy()], Y_all[tr_idx.numpy()]
    Ap, Bp, Yp = A_tr[:200], B_tr[:200], Y_tr[:200]
    t_start = time.time()
    CONSTS = [0, 1, 2, 3, 4, 5, P]
    leaves = ([("leaf", "a"), ("leaf", "b")]
              + [("leaf", c) for c in CONSTS])
    by_size = {1: []}
    seen = set()
    for e in leaves:
        sig = dsl_ev(e, Ap, Bp).tobytes()
        if sig in seen:
            continue
        seen.add(sig)
        by_size[1].append(e)
    tried = 0

    def test_size(size):
        nonlocal tried
        for e in by_size[size]:
            tried += 1
            if float((dsl_ev(e, Ap, Bp) == Yp).mean()) == 1.0:
                if bool((dsl_ev(e, A_tr, B_tr) == Y_tr).all()):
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
                            sig = dsl_ev(e, Ap, Bp).tobytes()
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


if __name__ == "__main__":
    main()
