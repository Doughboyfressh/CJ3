"""Round 5 common code — probe-oracle extraction.

Shared helpers: donor loading (round-4 curriculum donor, warm mod-113
donor, round-4 direction-2 program-generated donor), hidden-state
extraction, MLP probe training/evaluation, AST enumerator (memoised
lists to size 5, streamed size 7), verification helpers, null builders.

Honesty note (read before reusing): the probe route is GREY-BOX, not
strict cold. It reads the donor's internal hidden states, which
requires running the donor's forward pass — but it never uses the
donor's input-output behaviour as supervision for the intermediate:
the intermediate supervision comes from inside the donor (hidden
states), and the final verification is against the donor on all inputs.
Strict cold (weights only, no forward pass) is NOT what this round
tests; the report says so explicitly.
"""
import importlib.util
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)
P = 113
R4 = "../pi-eat-weights-novel-3"
PROTO = "../pi-eat-weights-prototype"


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


d1 = _load_module("r5_d1", f"{R4}/d1_curriculum.py")
warm_mod = _load_module("r5_warm", f"{PROTO}/train_donor.py")
d2 = _load_module("r5_d2", f"{R4}/d2_program_weights.py")


# ---------------------------------------------------------------- donors
def load_s2(path=f"{R4}/donor_s2.pt"):
    ck = torch.load(path)
    two = d1.TwoLayer(d=ck["d"])
    two.load_state_dict(ck["state"])
    two.eval()
    return two, ck


def load_warm(path=f"{PROTO}/donor_grok.pt"):
    ck = torch.load(path)
    m = warm_mod.TinyTransformer(p=ck["p"], d=ck["d"], heads=ck["heads"])
    m.load_state_dict(ck["state"])
    m.eval()
    return m, ck


def build_bump(m=113, shape="triangular"):
    W = d2.bump_weights(m, shape)
    net = d2.BumpNet(*W)
    net.eval()
    return net


def random_two(d=128, seed=123):
    torch.manual_seed(seed)
    two = d1.TwoLayer(d=d)
    two.eval()
    return two


def shuffle_model(model, seed=123):
    import copy
    m2 = copy.deepcopy(model)
    torch.manual_seed(seed)
    with torch.no_grad():
        for p in m2.parameters():
            flat = p.view(-1).clone()
            flat = flat[torch.randperm(flat.numel())]
            p.copy_(flat.view(p.shape))
    m2.eval()
    return m2


# ------------------------------------------------------- hidden states
def triples(n, seed):
    g = torch.Generator().manual_seed(seed)
    a = torch.randint(0, P, (n,), generator=g)
    b = torch.randint(0, P, (n,), generator=g)
    c = torch.randint(0, P, (n,), generator=g)
    return a, b, c


def pairs(n, seed):
    g = torch.Generator().manual_seed(seed)
    a = torch.randint(0, P, (n,), generator=g)
    b = torch.randint(0, P, (n,), generator=g)
    return a, b


@torch.no_grad()
def H1_two(two, a, b, c):
    hs = []
    for i in range(0, len(a), 4096):
        hs.append(two.layer1_out(d1.xy(a[i:i + 4096], b[i:i + 4096],
                                       c[i:i + 4096]))[:, -1, :])
    return torch.cat(hs).numpy().astype(np.float64)


@torch.no_grad()
def H2_two(two, a, b, c):
    hs = []
    for i in range(0, len(a), 4096):
        h1 = two.layer1_out(d1.xy(a[i:i + 4096], b[i:i + 4096],
                                  c[i:i + 4096]))
        h = two.ln3(h1 + two.attn2(h1, h1, h1, need_weights=False)[0])
        h = two.ln4(h + two.mlp2(h))
        hs.append(h[:, -1, :])
    return torch.cat(hs).numpy().astype(np.float64)


@torch.no_grad()
def H_warm(model, a, b):
    hs = []
    for i in range(0, len(a), 4096):
        x = torch.stack([a[i:i + 4096], b[i:i + 4096],
                         torch.full_like(a[i:i + 4096], P)], dim=1)
        h = model.tok(x) + model.pos(torch.arange(3))
        h = model.ln1(h + model.attn(h, h, h, need_weights=False)[0])
        h = model.ln2(h + model.mlp(h))
        hs.append(h[:, -1, :])
    return torch.cat(hs).numpy().astype(np.float64)


@torch.no_grad()
def hidden_bump(net, a, b):
    """Post-ReLU hidden activations of the bump net (n, 2m+1)."""
    hs = []
    for i in range(0, len(a), 4096):
        ab = torch.stack([a[i:i + 4096], b[i:i + 4096]], dim=1)
        m = net.l3.out_features
        x = torch.cat([F.one_hot(ab[:, 0], m).float(),
                       F.one_hot(ab[:, 1], m).float()], dim=1)
        h1 = net.l1(x)
        hs.append(F.relu(net.l2(h1)))
    return torch.cat(hs).numpy().astype(np.float64)


@torch.no_grad()
def out_two(two, a, b, c):
    ps = []
    for i in range(0, len(a), 4096):
        ps.append(two(d1.xy(a[i:i + 4096], b[i:i + 4096],
                            c[i:i + 4096])).argmax(-1))
    return torch.cat(ps).numpy()


@torch.no_grad()
def out_warm(model, a, b):
    ps = []
    for i in range(0, len(a), 4096):
        x = torch.stack([a[i:i + 4096], b[i:i + 4096],
                         torch.full_like(a[i:i + 4096], P)], dim=1)
        ps.append(model(x).argmax(-1))
    return torch.cat(ps).numpy()


@torch.no_grad()
def out_bump(net, a, b):
    ps = []
    for i in range(0, len(a), 4096):
        ps.append(net(torch.stack([a[i:i + 4096], b[i:i + 4096]], dim=1)).argmax(-1))
    return torch.cat(ps).numpy()


# ---------------------------------------------------------------- probe
def train_probe(X, y, hidden=128, steps=3000, seed=0, n_classes=P,
                lr=1e-3):
    """MLP probe. X: (n, d) float64, y: (n,) int. 80/20 split by seed.
    Returns (net, heldout_acc, n_train, n_test)."""
    torch.manual_seed(seed)
    n = len(X)
    perm = torch.randperm(n)
    tr, te = perm[:int(n * 0.8)], perm[int(n * 0.8):]
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)
    net = nn.Sequential(nn.Linear(X.shape[1], hidden), nn.ReLU(),
                        nn.Linear(hidden, hidden), nn.ReLU(),
                        nn.Linear(hidden, n_classes))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0)
    for step in range(1, steps + 1):
        net.train()
        idx = tr[torch.randint(0, len(tr), (512,))]
        opt.zero_grad()
        loss = F.cross_entropy(net(X_t[idx]), y_t[idx])
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        acc = (net(X_t[te]).argmax(-1) == y_t[te]).float().mean().item()
    return net, acc, int(len(tr)), int(len(te))


def probe_apply(net, X):
    net.eval()
    X_t = torch.tensor(X, dtype=torch.float32)
    with torch.no_grad():
        outs = []
        for i in range(0, len(X_t), 4096):
            outs.append(net(X_t[i:i + 4096]).argmax(-1))
    return torch.cat(outs).numpy()


def probe_acc_on(net, X, y):
    return float(np.mean(probe_apply(net, X) == y))


# ------------------------------------------------------------- enumerator
OPS = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "%": lambda a, b: np.where(b == 0, 0, np.mod(a, np.where(b == 0, 1, b))),
}


def _leaf_fns(var_names, consts):
    leaves = []
    for name in var_names:
        leaves.append((name, (lambda nm: (lambda env: env[nm]))(name)))
    for c in consts:
        leaves.append((str(c), (lambda cc: (lambda env: np.full_like(
            next(iter(env.values())), cc)))(c)))
    return leaves


def expr_lists(var_names, consts=(0, 1, 2, 3, 4, 5, 113)):
    """Memoised expression lists for sizes 1, 3, 5. Size 7 is streamed
    by the search (too large to materialise: ~4.7M entries at 3 vars)."""
    leaves = _leaf_fns(var_names, consts)
    lists = {1: leaves}
    for size in (3, 5):
        out = []
        for op, f in OPS.items():
            # only odd-sized children exist (1, 3, 5); ls + rs = size - 1
            for ls in range(1, size - 1):
                rs = size - 1 - ls
                if ls not in lists or rs not in lists:
                    continue
                for lt, lf in lists[ls]:
                    for rt, rf in lists[rs]:
                        out.append((f"({lt} {op} {rt})",
                                    (lambda lf=lf, rf=rf, f=f:
                                     (lambda env: f(lf(env), rf(env))))()))
        lists[size] = out
    return lists


def _iter_size7(lists):
    """Yield (tree, fn) for all size-7 expressions from memoised lists."""
    for op, f in OPS.items():
        for ls, rs in ((1, 5), (3, 3), (5, 1)):
            for lt, lf in lists[ls]:
                for rt, rf in lists[rs]:
                    yield (f"({lt} {op} {rt})",
                           (lambda lf=lf, rf=rf, f=f:
                            (lambda env: f(lf(env), rf(env))))())


def search(env, y, var_names, sizes=(1, 3, 5, 7), sig_n=200,
           consts=(0, 1, 2, 3, 4, 5, 113), require_vars=True, *, include_outputs=False):
    """Enumerate programs over env vars; find one matching y on ALL of
    env's points. Signature dedup on the first sig_n points (warm-prototype
    method). Returns (found_dict_or_None, candidates_tried,
    distinct_signatures). With include_outputs, keep the winning expression's
    values on the complete input set for comparison with a fresh donor run.

    require_vars (default True): skip constant programs (no variable in
    the tree). A constant "extraction" is degenerate: it matches a
    collapsed oracle, not a real intermediate. Round 5 caught this the
    hard way — a shuffled donor's probe collapsed to predicting 88 for
    all 2000 induction points, and the constant program (113 - (5*5))
    = 88 "matched" it. The bar was wrong; this guard fixes it.
    """
    lists = expr_lists(var_names, consts)
    sig_idx = np.arange(min(sig_n, len(y)))
    sig_env = {k: v[sig_idx] for k, v in env.items()}
    seen = set()
    tried = 0
    found = None

    def consider(tree, fn):
        nonlocal tried, found
        if require_vars and not any(v in tree for v in var_names):
            return False
        tried += 1
        try:
            sig = tuple(fn(sig_env).tolist())
        except Exception:
            return False
        if sig in seen:
            return False
        seen.add(sig)
        try:
            values = fn(env)
            ok = np.array_equal(values, y)
        except Exception:
            return False
        if ok:
            n_ops = tree.count(" + ") + tree.count(" - ") + \
                tree.count(" * ") + tree.count(" % ")
            found = {"program": tree, "nodes": 2 * n_ops + 1,
                     "candidates_tried": tried}
            if include_outputs:
                found["outputs"] = values.tolist()
            return True
        return False

    for size in sizes:
        if size == 7:
            it = _iter_size7(lists)
        else:
            it = lists[size]
        for tree, fn in it:
            if consider(tree, fn):
                return found, tried, len(seen)
        if found:
            break
    return found, tried, len(seen)


# ------------------------------------------------------------- verification
def all_triples():
    a = torch.arange(P).repeat_interleave(P * P)
    b = torch.arange(P).repeat_interleave(P).repeat(P)
    c = torch.arange(P).repeat(P * P)
    return a.numpy(), b.numpy(), c.numpy()


def all_pairs():
    a = torch.arange(P).repeat_interleave(P).numpy()
    b = torch.arange(P).repeat(P).numpy()
    return a, b


def verify_triples(fn, truth_fn):
    """fn(a, b, c) -> predicted y on all 1,442,897 triples.
    Returns (match_vs_truth, n_wrong, wrong_idx_sample)."""
    a, b, c = all_triples()
    pred = fn(a, b, c)
    truth = truth_fn(a, b, c)
    wrong = np.nonzero(pred != truth)[0]
    return float(np.mean(pred == truth)), len(wrong), wrong[:10].tolist()
