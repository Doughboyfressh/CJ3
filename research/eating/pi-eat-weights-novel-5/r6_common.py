"""Round 6 common code — causal-intervention extraction on donor_s2.

Applies the INTERVENTIONS.md method (force a hidden state, check whether
the recovered program predicts the donor's changed behaviour) to the
round-5 curriculum donor donor_s2.pt, whose recovered program is
p1 = ((a+b)%113), p2 = ((s+c)%113).

Intervention site: layer-1 hidden state at the '=' position (row 3 of
the 4-position sequence), the 128-dim vector from which the round-5 MLP
probe decodes s at 1.0000. To force s to a target value v, borrow that
row from a donor run on an ordinary input whose TRUE s equals v
(canonical source: (a'=v, b'=0, c'=0)).

CAVEAT (stated, as INTERVENTIONS.md does for its own donor): every s is
reachable by some ordinary input, so a forced endpoint can also be
reached by an ordinary input — the patch tests causal routing through
the '=' row, not an off-manifold state. Two further confounds are
measured, not assumed away:
  (1) layer 2's attention reads ALL FOUR H1 rows, so the target's own
      a/b rows remain present under the patch — if layer 2 reads a/b
      directly, the patch cannot move the output;
  (2) the borrowed '=' row may carry partial a'/b' information (round 5:
      probe decodes a/b from H1 at ~0.55), so the source choice may matter.
Both are tested by invariance checks (r6_invariance.py), not assumed.

Honesty note: this is GREY-BOX (like round 5), not strict cold — it runs
the donor's forward pass and patches internal states. It AUDITS a
proposed program's causal role; it does not DISCOVER one. The program
under test comes from round 5's probe-oracle route.
"""
import hashlib
import importlib.util
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(2)
P = 113
R4 = "../pi-eat-weights-novel-4"
R3 = "../pi-eat-weights-novel-3"
R6 = "."


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C = _load_module("r6_r5common", f"{R4}/r5_common.py")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- donor
def load_s2(path=f"{R3}/donor_s2.pt"):
    return C.load_s2(path)


# ------------------------------------------------------- patched forward
@torch.no_grad()
def layer2_logits(two, H1):
    """Run layer 2 on a batch of H1 tensors (n, 4, d) -> logits (n, P)."""
    h = two.ln3(H1 + two.attn2(H1, H1, H1, need_weights=False)[0])
    h = two.ln4(h + two.mlp2(h))
    return two.out(h[:, -1, :])


@torch.no_grad()
def H1_for(two, a, b, c, bs=4096):
    """Layer-1 hidden states (n, 4, d) as a torch tensor (float32)."""
    d1 = C.d1
    outs = []
    for i in range(0, len(a), bs):
        outs.append(two.layer1_out(
            d1.xy(a[i:i + bs], b[i:i + bs], c[i:i + bs])))
    return torch.cat(outs)


@torch.no_grad()
def out_for(two, a, b, c, bs=4096):
    """Unpatched donor argmax outputs for inputs (a, b, c)."""
    return C.out_two(two, a, b, c)


# ------------------------------------------------------------- grids
def canonical_targets():
    """All (s, c) pairs with canonical (a=s, b=0): 12,769 targets.
    Returns (a, b, c, s) as int64 numpy arrays, s = (a+b)%113."""
    s = np.repeat(np.arange(P), P)
    c = np.tile(np.arange(P), P)
    a = s.copy()
    b = np.zeros_like(s)
    return a, b, c, s


def source_rows(two, variant=0):
    """Borrowed '=' rows, one per forced value v (0..112).
    variant 0 (canonical): source (a'=v, b'=0, c'=0).
    variant 1: (0, v, 0). variant 2: (1, (v-1)%113, 0).
    variant 3: ((v-1)%113, 1, 0). All have true s = v.
    Returns (113, d) float32 tensor of H1[:, -1, :] rows."""
    v = np.arange(P)
    if variant == 0:
        a, b = v, np.zeros_like(v)
    elif variant == 1:
        a, b = np.zeros_like(v), v
    elif variant == 2:
        a, b = np.ones_like(v), (v - 1) % P
    else:
        a, b = (v - 1) % P, np.ones_like(v)
    c = np.zeros_like(v)
    H1 = H1_for(two, torch.tensor(a), torch.tensor(b), torch.tensor(c))
    return H1[:, -1, :].clone()


def patched_outputs(two, H1_tgt, src_rows, bs=4096):
    """For every forced value v (rows of src_rows), run layer 2 on the
    target H1 with the '=' row replaced by src_rows[v].
    Returns (113, n) int64 numpy array of argmax outputs."""
    n = len(H1_tgt)
    out = np.zeros((P, n), dtype=np.int64)
    for v in range(P):
        H = H1_tgt.clone()
        H[:, -1, :] = src_rows[v]
        preds = []
        for i in range(0, n, bs):
            preds.append(layer2_logits(two, H[i:i + bs]).argmax(-1))
        out[v] = torch.cat(preds).numpy()
    return out


# ------------------------------------------------------------- programs
def p1(a, b):
    return (a + b) % P


def p2(s, c):
    return (s + c) % P


def truth(a, b, c):
    return ((a + b) % P + c) % P
