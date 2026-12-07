"""Direction 3 — Scale warm eating to a real small model: eat what matters.

One tiny transformer (2 layers, d=64, 4 heads) trained on FOUR behaviours
at once, as a single multi-skill model — the first step from one donor per
behaviour toward a real model with many behaviours:

  S0 copy-first: [SK0, a, b, '='] -> a
  S1 copy-last:  [SK1, a, b, '='] -> b
  S2 add-mod:    [SK2, a, b, '='] -> (a+b)%113
  S3 facts:      [SK3, k, 0, '='] -> v[k], a fixed table of 20 facts
                 (k in 0..19; v[k] drawn once, seed 42, recorded below)

What matters, ranked (from the user's scaling answer): reasoning circuits
first, skills second, knowledge as DATA third. So the eating is:
  (a) skills/reasoning (S0/S1/S2): warm probe-to-program, one behaviour
      at a time, each program verified exactly at 100% held-out;
  (b) facts (S3): extracted as a RETRIEVABLE TABLE the program queries —
      not as logic. Facts are memorisation by design; the eating is
      recovering the table exactly.

Training: mixed batches, skill weights S2 0.5 / S0 0.2 / S1 0.2 / S3 0.1
(S2 is the grokking long pole; the others learn fast). S0/S1/S2 train on
30% of their 12,769 pairs; S3 trains on all 20 keys. Up to 12k steps,
early stop when S0/S1/S2 test >= 0.999 and S3 train == 1.0.

Nulls: shuffled model — all four inductions must fail. Also the
single-task warm donor's 5,500-step grokking is the reference for whether
multi-task training hurts S2.
"""
import json, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)
P = 113
VOCAB = 118  # values 0..112, '=' = 113, skills SK0..SK3 = 114..117
EQ = 113
SK = [114, 115, 116, 117]
FACTS = {k: int(v) for k, v in enumerate(
    np.random.default_rng(42).integers(0, P, size=20))}

class MultiSkill(nn.Module):
    def __init__(self, d=64, heads=4):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, d)
        self.pos = nn.Embedding(4, d)
        self.attn1 = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        self.mlp1 = nn.Sequential(nn.Linear(d, 4 * d), nn.ReLU(), nn.Linear(4 * d, d))
        self.attn2 = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln3 = nn.LayerNorm(d)
        self.ln4 = nn.LayerNorm(d)
        self.mlp2 = nn.Sequential(nn.Linear(d, 4 * d), nn.ReLU(), nn.Linear(4 * d, d))
        self.out = nn.Linear(d, P)
    def forward(self, x):
        h = self.tok(x) + self.pos(torch.arange(4, device=x.device))
        h = self.ln1(h + self.attn1(h, h, h, need_weights=False)[0])
        h = self.ln2(h + self.mlp1(h))
        h = self.ln3(h + self.attn2(h, h, h, need_weights=False)[0])
        h = self.ln4(h + self.mlp2(h))
        return self.out(h[:, -1, :])

def seqs(skill, a, b):
    return torch.stack([torch.full_like(a, SK[skill]), a, b,
                        torch.full_like(a, EQ)], dim=1)

def target(skill, a, b):
    if skill == 0:
        return a
    if skill == 1:
        return b
    if skill == 2:
        return (a + b) % P
    # skill 3: a is the key k, b is ignored (0)
    return torch.tensor([FACTS[int(k)] for k in a.tolist()])

def train(steps=12000, seed=0, out="donor_multi.pt", logf=None):
    torch.manual_seed(seed)
    a_all = torch.arange(P).repeat_interleave(P)
    b_all = torch.arange(P).repeat(P)
    perm = torch.randperm(len(a_all))
    tr_idx, te_idx = perm[:int(len(a_all) * 0.30)], perm[int(len(a_all) * 0.30):]
    model = MultiSkill()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1.0)
    weights = [0.2, 0.2, 0.5, 0.1]
    def acc(skill, idx=None):
        model.eval()
        with torch.no_grad():
            if skill == 3:
                ks = torch.arange(20)
                x = seqs(3, ks, torch.zeros(20, dtype=torch.long))
                pred = model(x).argmax(-1)
                y = torch.tensor([FACTS[int(k)] for k in ks])
                return (pred == y).float().mean().item()
            idx = te_idx if idx is None else idx
            preds = []
            for i in range(0, len(idx), 4096):
                ch = idx[i:i+4096]
                preds.append(model(seqs(skill, a_all[ch], b_all[ch])).argmax(-1))
            pred = torch.cat(preds)
            return (pred == target(skill, a_all[idx], b_all[idx])).float().mean().item()
    t0 = time.time(); done_at = None
    for step in range(1, steps + 1):
        model.train()
        skill = int(np.random.choice(4, p=weights))
        if skill == 3:
            ks = torch.randint(0, 20, (512,))
            x = seqs(3, ks, torch.zeros(512, dtype=torch.long))
            y = torch.tensor([FACTS[int(k)] for k in ks])
        else:
            idx = tr_idx[torch.randint(0, len(tr_idx), (512,))]
            x = seqs(skill, a_all[idx], b_all[idx])
            y = target(skill, a_all[idx], b_all[idx])
        opt.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward(); opt.step()
        if step % 1000 == 0 or step == 1:
            a0, a1, a2, a3 = acc(0), acc(1), acc(2), acc(3)
            msg = (f"[train] step {step} loss {loss.item():.4f} "
                   f"S0 {a0:.4f} S1 {a1:.4f} S2 {a2:.4f} S3 {a3:.4f} {time.time()-t0:.0f}s")
            print(msg, flush=True)
            if logf: logf.write(msg + "\n"); logf.flush()
            if a0 >= 0.999 and a1 >= 0.999 and a2 >= 0.999 and a3 >= 0.999:
                done_at = step; break
    final = {f"S{i}": acc(i) for i in range(4)}
    print(f"[train] FINAL {final} steps {step} done_at {done_at} wall {time.time()-t0:.0f}s", flush=True)
    torch.save({"state": model.state_dict(), "facts": FACTS, "final": final,
                "steps": step, "done_at": done_at}, out)
    return model, final

# ---- warm induction: small enumerator over arithmetic expressions ----
OPS = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "%": lambda a, b: np.where(b == 0, 0, a % b),
}

def gen_exprs(leaves, size):
    """Yield (tree, fn) for expressions of exactly `size` AST nodes.
    size 1: leaves. size>=3: op(left, right) with sizes summing to size-1."""
    if size == 1:
        for name, fn in leaves:
            yield (name, fn)
        return
    for op, f in OPS.items():
        for ls in range(1, size - 1):
            rs = size - 1 - ls
            if rs < 1:
                continue
            for lt, lf in gen_exprs(leaves, ls):
                for rt, rf in gen_exprs(leaves, rs):
                    yield (f"({lt} {op} {rt})",
                           lambda a, b, lf=lf, rf=rf, f=f: f(lf(a, b), rf(a, b)))

def eat_skill(model, skill, n_induce=2000, seed=0):
    """Probe the model on the skill's full space; search for a program;
    verify 100% on held-out pairs. Returns the result dict."""
    a_all = torch.arange(P).repeat_interleave(P)
    b_all = torch.arange(P).repeat(P)
    model.eval()
    with torch.no_grad():
        outs = []
        for i in range(0, len(a_all), 4096):
            ch = slice(i, i + 4096)
            outs.append(model(seqs(skill, a_all[ch], b_all[ch])).argmax(-1))
        y = torch.cat(outs).numpy()
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(a_all))
    ind_idx, hold_idx = perm[:n_induce], perm[n_induce:]
    ai, bi, yi = a_all.numpy()[ind_idx], b_all.numpy()[ind_idx], y[ind_idx]
    leaves = [("a", lambda a, b: a), ("b", lambda a, b: b),
              ("0", lambda a, b: np.zeros_like(a)), ("1", lambda a, b: np.ones_like(a)),
              ("2", lambda a, b: np.full_like(a, 2)), ("3", lambda a, b: np.full_like(a, 3)),
              ("4", lambda a, b: np.full_like(a, 4)), ("5", lambda a, b: np.full_like(a, 5)),
              ("113", lambda a, b: np.full_like(a, 113))]
    # signature dedup on a 200-probe subset (warm-prototype method)
    sig_idx = np.arange(200)
    seen = set()
    tried = 0
    found = None
    for size in (1, 3, 5, 7):
        for tree, fn in gen_exprs(leaves, size):
            tried += 1
            try:
                sig = tuple(fn(ai[sig_idx], bi[sig_idx]).tolist())
            except Exception:
                continue
            if sig in seen:
                continue
            seen.add(sig)
            if np.array_equal(fn(ai, bi), yi):
                ah, bh, yh = a_all.numpy()[hold_idx], b_all.numpy()[hold_idx], y[hold_idx]
                held = float(np.mean(fn(ah, bh) == yh))
                found = {"program": tree, "nodes": size, "candidates_tried": tried,
                         "held_out_match": held,
                         "held_out_n": int(len(hold_idx))}
                break
        if found:
            break
    return found, tried, len(a_all)

def eat_facts(model):
    """Probe all 20 keys; the extracted table is the eating (data, not logic)."""
    ks = torch.arange(20)
    model.eval()
    with torch.no_grad():
        pred = model(seqs(3, ks, torch.zeros(20, dtype=torch.long))).argmax(-1).tolist()
    table = {int(k): int(v) for k, v in zip(ks.tolist(), pred)}
    match = all(table[k] == FACTS[k] for k in FACTS)
    return {"table": table, "table_matches_true_facts": match,
            "n_entries": len(table)}

def shuffle_model(model):
    import copy
    m2 = copy.deepcopy(model)
    with torch.no_grad():
        for p in m2.parameters():
            flat = p.view(-1).clone()
            flat = flat[torch.randperm(flat.numel())]
            p.copy_(flat.view(p.shape))
    return m2

def main():
    t0 = time.time()
    logf = open("d3_run.log", "w")
    res = {"facts_table_true": FACTS}
    model, final = train(logf=logf)
    res["train"] = {"final_test": final}
    # eat each skill warm
    for skill in (0, 1, 2):
        found, tried, n = eat_skill(model, skill)
        res[f"S{skill}"] = {"found": found, "candidates_tried": tried,
                            "space_size": n}
        print(f"[eat] S{skill}: {found}", flush=True)
    res["S3"] = eat_facts(model)
    print(f"[eat] S3 facts: {res['S3']}", flush=True)
    # nulls: shuffled model
    torch.manual_seed(123)
    sm = shuffle_model(model)
    res["null_shuffled"] = {}
    for skill in (0, 1, 2):
        found, tried, n = eat_skill(sm, skill)
        res["null_shuffled"][f"S{skill}"] = {"found": found, "candidates_tried": tried}
        print(f"[null] shuffled S{skill}: {found}", flush=True)
    res["null_shuffled"]["S3"] = eat_facts(sm)
    # library accounting
    n_params = sum(p.numel() for p in model.parameters())
    res["library"] = {
        "model_params": int(n_params),
        "programs": {f"S{i}": (res[f"S{i}"]["found"] or {}).get("program")
                     for i in range(3)},
        "fact_table_entries": res["S3"]["n_entries"],
    }
    res["wall_s"] = time.time() - t0
    with open("d3.json", "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2), flush=True)

if __name__ == "__main__":
    main()
