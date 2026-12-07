"""Idea 4 — Softwell as the instrument.

The modeled chip (examples/native/rt.pi, read via `git show HEAD:path`) has
rt_gpu_launch / rt_sw_gpu / rt_sw_mvf32 / rt_sw_mvq8 / rt_gpu_get, and
chipworld.pi enumerates kernel variants, launches each, reads the bus clock,
and keeps only exactly-correct variants. Pi can already WATCH a program
execute on the machine. The question: does the execution TRACE reveal the
program in a way the weights do not?

Prototype (read-only; CJ3 untouched, its suite never run):
  1. Write the mod-113 donor's forward pass as a KERNEL PROGRAM: a sequence
     of chip kernel calls (mvf32 matmuls + elementwise ops) with shapes.
     This is the trace schema.
  2. Simulate the trace in Python (donor weights, chunked): run the kernel
     program on all 12,769 inputs, recording per call the op, shapes, and
     a checksum + activation stats of its output. Verify the trace's
     outputs match the donor at 100% (faithful execution).
  3. Analyse the trace:
     (a) Is the kernel SEQUENCE input-dependent? (A transformer forward
         pass is straight-line: no data-dependent control flow. Verify by
         hashing the sequence across inputs.)
     (b) Do the trace's MEASUREMENTS (per-call activation stats, which on
         the real chip drive mvq8 scales / cycle counts) predict s or the
         output better than chance? Fourier R^2 of each call's stats vs s.
     (c) Reconstruct the program from the trace: the kernel sequence +
         shapes. Report its size (calls + constants incl. weights) vs the
         12,769-entry lookup. Does it compress? Does it reveal the
         ALGORITHM (Fourier structure) or only the IMPLEMENTATION (op order)?
  4. Nulls: random / shuffled donors — same kernel sequence by construction;
     the trace must not distinguish them except through the weights.
  5. Record what full Pi-driven tracing needs (the bridge build, in
     progress: dedicated chip phrases + jobs + profile recording) and what
     it would and would not add — the bridge enables the WORKFLOW, it does
     not by itself make traces eatable.

Derivation uses weights + input indices only. The donor model is run only
in verification, afterwards.
"""
import hashlib, json, math, time
import numpy as np
import torch

torch.set_num_threads(2)
import sys
sys.path.insert(0, "/home/hatch/workspace/pi-eat-weights-novel")
sys.path.insert(0, "/home/hatch/workspace/pi-eat-weights-prototype")
sys.path.insert(0, "/home/hatch/workspace/pi-eat-weights-cold")
from i1_sym import all_pairs, load_sd, P  # noqa: E402
from circuit import layernorm  # noqa: E402
from i1_verify import donor_predict  # noqa: E402

BASE = "/home/hatch/workspace/pi-eat-weights-prototype"
NOVEL = "/home/hatch/workspace/pi-eat-weights-novel"


def kernel_program(sd, a, b, chunk=4096):
    """Run the donor forward pass as an explicit kernel program.
    Returns (logits, trace) where trace is a list of calls:
    {op, in_shapes, out_shape, out_checksum, out_maxabs, out_meanabs}
    recorded per chunk (checksums aggregated over the chunk)."""
    trace = []
    outs = []
    Wqkv = sd["attn.in_proj_weight"]; bqkv = sd["attn.in_proj_bias"]
    Wq, Wk, Wv = Wqkv[0:128], Wqkv[128:256], Wqkv[256:384]
    bq, bk, bv = bqkv[0:128], bqkv[128:256], bqkv[256:384]
    Wo, bo = sd["attn.out_proj.weight"], sd["attn.out_proj.bias"]
    for i in range(0, len(a), chunk):
        aa, bb = a[i:i+chunk], b[i:i+chunk]
        n = len(aa)
        eq = torch.full_like(aa, P)
        x = torch.stack([aa, bb, eq], dim=1)
        calls = []

        def call(op, ins, out):
            calls.append({"op": op,
                          "in_shapes": [list(t.shape) for t in ins],
                          "out_shape": list(out.shape),
                          "out_checksum": float(out.double().sum().item()),
                          "out_maxabs": float(out.double().abs().max().item()),
                          "out_meanabs": float(out.double().abs().mean().item())})

        h0 = sd["tok.weight"][x] + sd["pos.weight"][torch.arange(3)]
        call("gather_embed", [x], h0)
        QKV = h0 @ Wqkv.T + bqkv
        call("mvf32_qkv", [h0, Wqkv], QKV)
        head_outs = []
        for h in range(4):
            sl = slice(h * 32, (h + 1) * 32)
            Q = h0 @ Wq[sl].T + bq[sl]
            K = h0 @ Wk[sl].T + bk[sl]
            V = h0 @ Wv[sl].T + bv[sl]
            S = Q @ K.transpose(-1, -2) / math.sqrt(32)
            call(f"mvf32_qk_h{h}", [Q, K], S)
            A = torch.softmax(S, dim=-1)
            call(f"softmax_h{h}", [S], A)
            head_outs.append(A @ V)
            call(f"mvf32_av_h{h}", [A, V], head_outs[-1])
        O = torch.cat(head_outs, dim=-1)
        attn_out = O @ Wo.T + bo
        call("mvf32_outproj", [O, Wo], attn_out)
        h1 = layernorm(h0 + attn_out, sd["ln1.weight"], sd["ln1.bias"])
        call("layernorm1", [h0, attn_out], h1)
        pre = h1 @ sd["mlp.0.weight"].T + sd["mlp.0.bias"]
        call("mvf32_mlp_up", [h1, sd["mlp.0.weight"]], pre)
        m = torch.relu(pre)
        call("relu", [pre], m)
        mlp_out = m @ sd["mlp.2.weight"].T + sd["mlp.2.bias"]
        call("mvf32_mlp_down", [m, sd["mlp.2.weight"]], mlp_out)
        h2 = layernorm(h1 + mlp_out, sd["ln2.weight"], sd["ln2.bias"])
        call("layernorm2", [h1, mlp_out], h2)
        logits = h2[:, -1, :] @ sd["out.weight"].T + sd["out.bias"]
        call("mvf32_unembed", [h2[:, -1, :], sd["out.weight"]], logits)
        outs.append(logits)
        if i == 0:
            trace = calls
        else:
            # sequence identity check: same ops and shapes (modulo batch dim)
            def norm(sh):
                return [("B" if j == 0 else d) for j, d in enumerate(sh)]
            assert [c["op"] for c in calls] == [c["op"] for c in trace], \
                "kernel sequence varies across chunks!"
            assert [norm(c["out_shape"]) for c in calls] == \
                   [norm(c["out_shape"]) for c in trace]
    return torch.cat(outs), trace


def run(tag, donor_path):
    t0 = time.time()
    sd = load_sd(donor_path)
    a, b = all_pairs()
    s = ((a + b) % P).numpy()
    logits, trace = kernel_program(sd, a, b)
    pred = donor_predict(donor_path)
    match = (logits.argmax(-1) == pred).float().mean().item()
    # (b) do per-call activation stats predict s? Fourier R^2 of each
    # call's chunk-aggregated stats is too coarse (4 chunks); instead use
    # per-input stats: recompute maxabs/meanabs of the MLP pre-activation
    # and of h1 per input (the two richest intermediates).
    _, Z = None, None
    # recompute per-input intermediates cheaply via staged pass
    from i1_sym import staged_h1_z
    h1, Z = staged_h1_z(sd, a, b)
    stats = {
        "h1_maxabs": h1.abs().max(1).values.numpy(),
        "h1_meanabs": h1.abs().mean(1).numpy(),
        "z_maxabs": Z.abs().max(1).values.numpy(),
        "z_meanabs": Z.abs().mean(1).numpy(),
        "z_active_frac": (Z > 0).double().mean(1).numpy(),
    }
    # Fourier R^2 of each stat vs s (8 signal freqs) and vs a,b separately
    t = torch.arange(P, dtype=torch.float64)
    def fourier_r2_stat(y, freqs, mode):
        y = torch.tensor(y, dtype=torch.float64)
        cols = [torch.ones(len(y), dtype=torch.float64)]
        ss = torch.tensor(s, dtype=torch.float64)
        aa = torch.tensor(a.numpy(), dtype=torch.float64)
        bb = torch.tensor(b.numpy(), dtype=torch.float64)
        if mode in ("s", "sab"):
            for k in freqs:
                w = 2 * math.pi * k * ss / P
                cols.append(torch.cos(w)); cols.append(torch.sin(w))
        if mode in ("ab", "sab"):
            for k in freqs:
                wa = 2 * math.pi * k * aa / P
                wb = 2 * math.pi * k * bb / P
                cols.append(torch.cos(wa)); cols.append(torch.sin(wa))
                cols.append(torch.cos(wb)); cols.append(torch.sin(wb))
        X = torch.stack(cols, dim=1)
        sol = torch.linalg.lstsq(X, y[:, None]).solution
        fit = (X @ sol)[:, 0]
        ss_res = ((y - fit) ** 2).sum()
        ss_tot = ((y - y.mean()) ** 2).sum()
        return float(1 - ss_res / ss_tot)
    freqs = [5, 7, 11, 14, 21, 37, 38, 46]
    stat_r2 = {}
    for name, y in stats.items():
        stat_r2[name] = {"vs_s": fourier_r2_stat(y, freqs, "s"),
                         "vs_ab": fourier_r2_stat(y, freqs, "ab")}
    n_calls = len(trace)
    n_weight_consts = sum(int(np.prod(v.shape)) for v in sd.values())
    out = {"tag": tag, "trace_faithful_argmax_vs_donor": match,
           "n_kernel_calls": n_calls,
           "kernel_ops": [c["op"] for c in trace],
           "n_weight_constants": n_weight_consts,
           "program_constants": n_weight_consts + n_calls,
           "lookup_entries": P * P,
           "stat_fourier_r2": stat_r2,
           "wall_s": time.time() - t0}
    json.dump(out, open(f"{NOVEL}/i4_{tag}.json", "w"), indent=1)
    print(f"[{tag}] trace faithful {match:.4f} | {n_calls} kernel calls | "
          f"constants {n_weight_consts} vs lookup 12769", flush=True)
    for name, r in stat_r2.items():
        print(f"    {name}: R2 vs s {r['vs_s']:.4f} vs ab {r['vs_ab']:.4f}",
              flush=True)
    return out


if __name__ == "__main__":
    run("grok", f"{BASE}/donor_grok.pt")
    run("random", f"{BASE}/donor_random.pt")
    run("shuffled", f"{BASE}/donor_shuffled.pt")
