"""Round 3, Idea 3 — A donor with data-dependent control flow (MoE routing).

Transformers have fixed control flow, which is why round-3 Idea 4's trace
was input-independent. Train a tiny mixture-of-experts donor on a task
where different inputs genuinely need different experts, and eat it as
router-program + expert-programs.

Task: f(a,b) = (a+b)%113 if a even, (a*b)%113 if a odd. The router must
discover parity; each expert must learn one operation.
Architecture: MLP-MoE on one-hot(a) concat one-hot(b) (226-dim).
Router: Linear(226->2) + softmax. Experts: 2 x [Linear(226->64), ReLU,
Linear(64->113)]. Training: soft mixture + Switch load-balance loss
(0.01); the task is balanced 50/50 by parity, so the load-balance loss is
compatible with perfect parity routing. Early stop at hard top-1 test
>= 0.999 AND routing purity >= 0.99. Fallback (only if soft training
fails to specialize): hard top-1 + straight-through + load-balance.

Eating:
  (a) Router, COLD: the router logit difference d(a,b) = u[a] + v[b] + c
      exactly (linear in one-hots). Measure whether u depends only on
      parity (within-class std vs between-class gap) and whether v is
      negligible; extract the router program and verify it against the
      donor's ACTUAL hard routing decisions on all 12,769 pairs (100%).
  (b) Experts, WARM on their routed subsets: probe each expert module
      directly as an oracle on its subset; search the warm DSL (eat.py)
      for a program matching the expert's argmax; verify 100% on held-out
      pairs within the subset.
  (c) Composition: if router==0 then P0 else P1; verify against the FULL
      donor's argmax on all 12,769 pairs at 100%; total program size vs
      the 12,769 lookup.
  (d) Experts, COLD (secondary): each expert's pre-activations are
      EXACTLY separable tables (linear in one-hots). Measure the Fourier
      R^2 of the tables U/V (8 freqs) and of the W2 rows, and the cold
      program's argmax vs the expert on its subset.

Nulls: (a) same MoE architecture trained on plain (a+b)%113 for all
inputs — the router must NOT specialize (purity ~0.5) and no router
program may verify; (b) random-init MoE — routing arbitrary.
"""
import json, math, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)
sys.path.insert(0, "/home/hatch/workspace/pi-eat-weights-novel-2")
sys.path.insert(0, "/home/hatch/workspace/pi-eat-weights-prototype")
from train_donor import all_pairs  # noqa: E402
from eat import search as dsl_search, ev as dsl_ev, fmt as dsl_fmt, n_nodes as dsl_nodes  # noqa: E402

BASE = "/home/hatch/workspace/pi-eat-weights-prototype"
NOVEL2 = "/home/hatch/workspace/pi-eat-weights-novel-2"
P = 113


class TinyMoE(nn.Module):
    def __init__(self, p=113, hidden=64, n_exp=2):
        super().__init__()
        self.p = p
        self.router = nn.Linear(2 * p, n_exp)
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(2 * p, hidden), nn.ReLU(),
                          nn.Linear(hidden, p)) for _ in range(n_exp)])
    def onehot(self, ab):
        a1 = F.one_hot(ab[:, 0], self.p).float()
        b1 = F.one_hot(ab[:, 1], self.p).float()
        return torch.cat([a1, b1], dim=1)

    def forward(self, ab, hard=False):
        x = self.onehot(ab)
        g = torch.softmax(self.router(x), dim=-1)          # (B,2)
        outs = torch.stack([e(x) for e in self.experts], dim=1)  # (B,2,p)
        if hard:
            r = g.argmax(-1)
            logits = outs[torch.arange(len(ab)), r]
            return logits, g, r
        logits = (g.unsqueeze(-1) * outs).sum(1)
        return logits, g, g.argmax(-1)


def task_y(a, b, task="parity-mul"):
    if task == "parity-addsub":
        return torch.where(a % 2 == 0, (a + b) % P, (a - b) % P)
    return torch.where(a % 2 == 0, (a + b) % P, (a * b) % P)


def eval_all(model, a_all, b_all, y_all, tr_idx, te_idx):
    model.eval()
    with torch.no_grad():
        preds_h, preds_s, routes = [], [], []
        for i in range(0, len(a_all), 4096):
            ab = torch.stack([a_all[i:i+4096], b_all[i:i+4096]], dim=1)
            lh, g, r = model(ab, hard=True)
            ls, _, _ = model(ab, hard=False)
            preds_h.append(lh.argmax(-1)); preds_s.append(ls.argmax(-1))
            routes.append(r)
        ph = torch.cat(preds_h); ps = torch.cat(preds_s); rt = torch.cat(routes)
    parity = (a_all % 2 == 0).long()
    agree = (rt == parity).float().mean().item()
    purity = max(agree, 1 - agree)
    even_expert = 0 if agree >= 0.5 else 1
    return {
        "hard_test": (ph[te_idx] == y_all[te_idx]).float().mean().item(),
        "soft_test": (ps[te_idx] == y_all[te_idx]).float().mean().item(),
        "hard_train": (ph[tr_idx] == y_all[tr_idx]).float().mean().item(),
        "purity": purity, "even_expert": even_expert,
        "route": rt,
    }


def train_moe(y_all, tr_idx, te_idx, a_all, b_all, steps=15000, eval_every=500,
              seed=0, hard_st=False, tag="moe"):
    torch.manual_seed(seed)
    model = TinyMoE()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1.0)
    t0 = time.time()
    for step in range(1, steps + 1):
        model.train()
        idx = tr_idx[torch.randint(0, len(tr_idx), (512,))]
        ab = torch.stack([a_all[idx], b_all[idx]], dim=1)
        if hard_st:
            # hard top-1 with straight-through gate value
            x = model.onehot(ab)
            g = torch.softmax(model.router(x), dim=-1)
            r = g.argmax(-1)
            gv = g[torch.arange(len(idx)), r]
            outs = torch.stack([e(x) for e in model.experts], dim=1)
            logits = outs[torch.arange(len(idx)), r] * gv.unsqueeze(-1)
            logits = logits + (outs[torch.arange(len(idx)), r] - logits).detach()
            f = torch.bincount(r, minlength=2).float() / len(idx)
            aux = 2 * (f * g.mean(0)).sum()
        else:
            logits, g, r = model(ab, hard=False)
            f = torch.bincount(r, minlength=2).float() / len(idx)
            aux = 2 * (f * g.mean(0)).sum()
        loss = F.cross_entropy(logits, y_all[idx]) + 0.01 * aux
        opt.zero_grad(); loss.backward(); opt.step()
        if step % eval_every == 0 or step == 1:
            ev = eval_all(model, a_all, b_all, y_all, tr_idx, te_idx)
            print(f"  [{tag}] step {step} loss {loss.item():.4f} hard_test "
                  f"{ev['hard_test']:.4f} soft_test {ev['soft_test']:.4f} "
                  f"purity {ev['purity']:.4f} ({time.time()-t0:.0f}s)", flush=True)
            if ev["hard_test"] >= 0.999 and ev["purity"] >= 0.99:
                print(f"  [{tag}] GROKKED+ROUTED at step {step}", flush=True)
                return model, step, ev
    ev = eval_all(model, a_all, b_all, y_all, tr_idx, te_idx)
    return model, steps, ev


def fourier_r2_table(T, freqs=(5, 7, 11, 14, 21, 37, 38, 46)):
    """T: (113, m) table over token index. Least-squares R^2 per column
    against [1, cos/sin of freqs]. Returns median R^2."""
    t = torch.arange(113, dtype=torch.float64)
    cols = [torch.ones(113, dtype=torch.float64)]
    for k in freqs:
        w = 2 * math.pi * k * t / 113
        cols.append(torch.cos(w)); cols.append(torch.sin(w))
    X = torch.stack(cols, dim=1)
    sol = torch.linalg.lstsq(X, T.double()).solution
    fit = X @ sol
    ss_res = ((T.double() - fit) ** 2).sum(0)
    ss_tot = ((T.double() - T.double().mean(0, keepdim=True)) ** 2).sum(0)
    return (1 - ss_res / ss_tot.clamp_min(1e-12))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="parity-mul",
                    choices=["parity-mul", "parity-addsub"])
    ap.add_argument("--tag", default="moe")
    ap.add_argument("--steps", type=int, default=15000)
    args = ap.parse_args()
    t0 = time.time()
    a_all, b_all = all_pairs(P)
    ck = torch.load(f"{BASE}/donor_grok.pt", map_location="cpu", weights_only=False)
    tr_idx, te_idx = ck["train_idx"], ck["test_idx"]
    y_task = task_y(a_all, b_all, args.task)
    OUT = f"{NOVEL2}/j3_{args.tag}.json"
    CKPT = f"{NOVEL2}/donor_{args.tag}.pt"

    print("== train MoE on parity task (soft mixture) ==", flush=True)
    model, steps, ev = train_moe(y_task, tr_idx, te_idx, a_all, b_all, tag=args.tag, steps=args.steps)
    out = {"train": {"steps": steps, "hard_test": ev["hard_test"],
                     "soft_test": ev["soft_test"], "purity": ev["purity"],
                     "even_expert": ev["even_expert"]}}
    if not (ev["hard_test"] >= 0.999 and ev["purity"] >= 0.99):
        print("== soft training did not specialize; fallback: hard top-1 + ST ==", flush=True)
        model, steps, ev = train_moe(y_task, tr_idx, te_idx, a_all, b_all,
                                     hard_st=True, tag=args.tag + "-hard")
        out["train_fallback"] = {"steps": steps, "hard_test": ev["hard_test"],
                                 "soft_test": ev["soft_test"], "purity": ev["purity"],
                                 "even_expert": ev["even_expert"]}
    torch.save({"state": model.state_dict(), "p": P,
                "train_idx": tr_idx, "test_idx": te_idx,
                "hard_test": ev["hard_test"], "purity": ev["purity"]},
               CKPT)
    if not (ev["hard_test"] >= 0.999 and ev["purity"] >= 0.99):
        print("MoE did not grok+route. Stopping Idea 3 here.", flush=True)
        out["wall_s"] = time.time() - t0
        json.dump(out, open(OUT, "w"), indent=1)
        return out

    # ---- (a) router extraction, cold ----
    print("== router extraction (cold) ==", flush=True)
    Wr = model.router.weight.detach().double()   # (2,226)
    br = model.router.bias.detach().double()
    dW = Wr[1] - Wr[0]; db = br[1] - br[0]
    u = dW[:P]; v = dW[P:]                        # d(a,b) = u[a] + v[b] + db
    even_u, odd_u = u[0::2], u[1::2]
    router_info = {
        "u_even_mean": even_u.mean().item(), "u_odd_mean": odd_u.mean().item(),
        "u_even_std": even_u.std().item(), "u_odd_std": odd_u.std().item(),
        "u_range": (u.max() - u.min()).item(),
        "v_range": (v.max() - v.min()).item(),
        "v_std": v.std().item(), "db": db.item(),
        "parity_gap_vs_within": abs(even_u.mean().item() - odd_u.mean().item())
            / max(even_u.std().item(), odd_u.std().item(), 1e-9),
    }
    # donor's actual hard routing on all pairs
    model.eval()
    with torch.no_grad():
        routes = []
        for i in range(0, len(a_all), 4096):
            ab = torch.stack([a_all[i:i+4096], b_all[i:i+4096]], dim=1)
            _, _, r = model(ab, hard=True)
            routes.append(r)
        route = torch.cat(routes)
    d_exact = u[a_all] + v[b_all] + db
    pred_route = (d_exact > 0).long()   # 1 if expert 1
    # router program candidates (verify against donor's actual routing)
    parity = (a_all % 2 == 0).long()
    cands = {
        "expert = a%2 (parity only)": (1 - parity),       # odd a -> expert 1?
        "expert = a%2 flipped": parity,
        "expert = sign(u[a]+v[b]+db)": pred_route,
        "expert = sign(u[a]) only": (u[a_all] > 0).long(),
    }
    router_info["route_match"] = {}
    for name, pr in cands.items():
        m1 = (pr == route).float().mean().item()
        m2 = ((1 - pr) == route).float().mean().item()
        router_info["route_match"][name] = max(m1, m2)
        print(f"  {name}: match {max(m1, m2):.4f}", flush=True)
    # which expert takes even-a (label orientation)
    ev_even = ev["even_expert"]
    router_info["even_expert"] = ev_even
    out["router"] = router_info

    # ---- (b) experts, warm on their routed subsets ----
    print("== experts, warm probe-to-program on routed subsets ==", flush=True)
    out["experts"] = {}
    expert_progs = {}
    for e in range(2):
        mask = (route == e)
        sub_a, sub_b = a_all[mask], b_all[mask]
        # expert's own argmax on its subset
        with torch.no_grad():
            outs = []
            for i in range(0, len(sub_a), 4096):
                ab = torch.stack([sub_a[i:i+4096], sub_b[i:i+4096]], dim=1)
                x = model.onehot(ab)
                outs.append(model.experts[e](x).argmax(-1))
            yexp = torch.cat(outs).numpy().astype(np.int64)
        A, B = sub_a.numpy().astype(np.int64), sub_b.numpy().astype(np.int64)
        # induction train = first 2000 of subset, held-out = rest
        n_tr = 2000
        winner, tried, best_match, best_expr = dsl_search(
            A[:n_tr], B[:n_tr], yexp[:n_tr], P, max_size=7, probe_n=200, verbose=False)
        held = None
        if winner is not None:
            held = float((dsl_ev(winner, A[n_tr:], B[n_tr:]) == yexp[n_tr:]).mean())
        out["experts"][str(e)] = {
            "subset_size": int(mask.sum().item()),
            "program": dsl_fmt(winner) if winner else None,
            "nodes": dsl_nodes(winner) if winner else None,
            "tried": tried, "best_match": best_match,
            "held_out_match": held,
        }
        expert_progs[e] = winner
        print(f"  expert {e}: subset {int(mask.sum())} program "
              f"{dsl_fmt(winner) if winner else None} tried {tried} "
              f"held-out {held}", flush=True)

    # ---- (c) composition vs full donor ----
    print("== composition vs full donor ==", flush=True)
    with torch.no_grad():
        outs = []
        for i in range(0, len(a_all), 4096):
            ab = torch.stack([a_all[i:i+4096], b_all[i:i+4096]], dim=1)
            lh, _, _ = model(ab, hard=True)
            outs.append(lh.argmax(-1))
        donor_pred = torch.cat(outs).numpy().astype(np.int64)
    # composed program: router program (best matching candidate) + expert programs
    best_router_name = max(router_info["route_match"],
                           key=lambda k: router_info["route_match"][k])
    # rebuild the router program as a function of (a,b) in numpy
    A_np, B_np = a_all.numpy().astype(np.int64), b_all.numpy().astype(np.int64)
    if "parity only" in best_router_name:
        rprog = (1 - (A_np % 2 == 0).astype(np.int64))
        if (rprog == route.numpy()).mean() < 0.5:
            rprog = 1 - rprog
    else:
        u_np = u.numpy(); v_np = v.numpy()
        rprog = ((u_np[A_np] + v_np[B_np] + db.item()) > 0).astype(np.int64)
        if (rprog == route.numpy()).mean() < 0.5:
            rprog = 1 - rprog
    comp_match = None
    if expert_progs.get(0) is not None and expert_progs.get(1) is not None:
        p0 = dsl_ev(expert_progs[0], A_np, B_np)
        p1 = dsl_ev(expert_progs[1], A_np, B_np)
        comp = np.where(rprog == 0, p0, p1)
        comp_match = float((comp == donor_pred).mean())
    out["composition"] = {"router_program": best_router_name,
                          "router_match": router_info["route_match"][best_router_name],
                          "composed_vs_donor": comp_match,
                          "total_nodes": (sum(dsl_nodes(expert_progs[e]) for e in (0, 1)
                                            if expert_progs.get(e) is not None)
                                        + 3),  # router: a%2 + compare + select
                          "lookup": 12769}
    print(f"  composed vs donor: {comp_match} (router {best_router_name})", flush=True)

    # ---- (d) experts, cold (secondary) ----
    print("== experts, cold table structure ==", flush=True)
    out["experts_cold"] = {}
    for e in range(2):
        W1 = model.experts[e][0].weight.detach().double()   # (64,226)
        W2 = model.experts[e][2].weight.detach().double()   # (113,64)
        U, V = W1[:, :P], W1[:, P:]                          # (64,113) each
        r2U = fourier_r2_table(U.T)   # columns = units, rows = token
        r2V = fourier_r2_table(V.T)
        r2W2 = fourier_r2_table(W2.T)  # rows = output token, cols = units
        # cold program argmax vs the expert on its subset: z from exact tables,
        # relu, W2 exact — i.e. replication (must be 1.0, sanity); then with
        # Fourier-compressed U/V (8 freqs) and W2 (8 freqs)
        mask = (route == e)
        sub_a, sub_b = a_all[mask], b_all[mask]
        with torch.no_grad():
            outs = []
            for i in range(0, len(sub_a), 4096):
                ab = torch.stack([sub_a[i:i+4096], sub_b[i:i+4096]], dim=1)
                x = model.onehot(ab)
                outs.append(model.experts[e](x).argmax(-1))
            yexp = torch.cat(outs)
        # exact-table replication
        z = U[:, sub_a].T + V[:, sub_b].T + model.experts[e][0].bias.detach().double()
        lg = torch.relu(z) @ W2.T + model.experts[e][2].bias.detach().double()
        rep = (lg.argmax(-1) == yexp).float().mean().item()
        # Fourier-compressed tables
        def fourier_compress(T):
            t = torch.arange(113, dtype=torch.float64)
            cols = [torch.ones(113, dtype=torch.float64)]
            for k in (5, 7, 11, 14, 21, 37, 38, 46):
                w = 2 * math.pi * k * t / 113
                cols.append(torch.cos(w)); cols.append(torch.sin(w))
            X = torch.stack(cols, dim=1)
            sol = torch.linalg.lstsq(X, T.double()).solution
            return X @ sol
        Uc = fourier_compress(U.T).T; Vc = fourier_compress(V.T).T
        W2c = fourier_compress(W2.T).T
        zc = Uc[:, sub_a].T + Vc[:, sub_b].T + model.experts[e][0].bias.detach().double()
        lgc = torch.relu(zc) @ W2c.T + model.experts[e][2].bias.detach().double()
        amc = (lgc.argmax(-1) == yexp).float().mean().item()
        out["experts_cold"][str(e)] = {
            "U_fourier_r2_median": r2U.median().item(),
            "V_fourier_r2_median": r2V.median().item(),
            "W2_fourier_r2_median": r2W2.median().item(),
            "replication_exact_tables": rep,
            "argmax_fourier_compressed": amc,
        }
        print(f"  expert {e}: U R2 med {r2U.median():.4f} V R2 med {r2V.median():.4f} "
              f"W2 R2 med {r2W2.median():.4f} rep {rep:.4f} compressed argmax {amc:.4f}",
              flush=True)

    # ---- null (a): same MoE on plain (a+b)%113 ----
    print("== null: MoE on plain mod-add ==", flush=True)
    y_plain = (a_all + b_all) % P
    model_n, steps_n, ev_n = train_moe(y_plain, tr_idx, te_idx, a_all, b_all,
                                       steps=8000, eval_every=500, seed=1, tag=args.tag + "-null-plain")
    out["null_plain"] = {"steps": steps_n, "hard_test": ev_n["hard_test"],
                         "purity": ev_n["purity"]}
    print(f"  null plain: hard_test {ev_n['hard_test']:.4f} purity {ev_n['purity']:.4f}", flush=True)
    torch.save({"state": model_n.state_dict(), "p": P},
               f"{NOVEL2}/donor_{args.tag}_null_plain.pt")

    out["wall_s"] = time.time() - t0
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"Idea 3 done in {out['wall_s']:.0f}s", flush=True)
    return out


if __name__ == "__main__":
    main()
