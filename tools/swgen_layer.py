#!/usr/bin/env python3
"""swgen_layer.py — generate libllama.sw assembly: one SmolLM transformer
layer as a Softwell machine-code program (M2). Build-time host tool.
Usage: python3 tools/swgen_layer.py T out.s [--noemb]
T = sequence length (tokens). The program is assembled for one T.
--noemb: skip the embedding step (M3 layers 1..29 take x = previous y).

Args-block contract (the driver fills args[i] = desc_base + 48*i):
  rows, grouped by tensor, T each, order:
    x h q k v attn o h2 g u m d y        (13*T descs)
  weights (10): embed ln1 q k v o ln2 gate up down
  whole (4): Q KV attn Kblock
  token cells (T): args hold the vRAM address of the cell with token id t
  rope cell (1): args hold the vRAM address of the cell with the position offset
Total args = 14*T + 15. This MUST match swlayer.pi exactly.

Layer math (per token t, positions 0..T-1):
  x = embed[tok]; h = rmsnorm(x, ln1, 1e-5)
  q = Wq.h; k = Wk.h; v = Wv.h; rope(Q); rope(Kblock)
  attn = GQA(Q, KV); o = Wo.attn; x = x + o
  h2 = rmsnorm(x, ln2, 1e-5); g = Wg.h2; u = Wu.h2; m = silu(g)*u
  d = Wd.m; y = x + d
K/V rows are written by the q/k/v matvecs directly into the KV buffer:
K block rows 0..T-1, V block rows T..2T-1 (the KV descriptor is (2T, 192)).
"""
import sys

ARGS_BASE = 2048
ROW_KINDS = ['x', 'h', 'q', 'k', 'v', 'attn', 'o', 'h2', 'g', 'u', 'm', 'd', 'y']
WEIGHTS = ['embed', 'ln1', 'q', 'k', 'v', 'o', 'ln2', 'gate', 'up', 'down']
WHOLE = ['Q', 'KV', 'attn', 'Kblock']


def row_idx(kind, t, T):
    return ROW_KINDS.index(kind) * T + t


def w_idx(name, T):
    return 13 * T + WEIGHTS.index(name)


def whole_idx(name, T):
    return 13 * T + 10 + WHOLE.index(name)


def tok_idx(t, T):
    return 13 * T + 14 + t


def rope_idx(T):
    return 14 * T + 14


def arg(i):
    return ARGS_BASE + 8 * i


def gen(T, embed=True):
    L = []
    A = L.append
    A(f"; libllama: one SmolLM transformer layer, T={T} tokens (M2)"
      + ("" if embed else ", no-embed variant (M3 layers 1..29)."))
    A("; Args-block contract: see swgen_layer.py header and swlayer.pi.")
    A("; r0 = 0. r1..r3 hold descriptor addresses; r4 holds a cell address.")

    def ld(r, i):
        A(f"  load r{r}, r0, {arg(i)}")

    for t in range(T):
        A(f"  ; token {t}: embed, rmsnorm, q/k/v projections")
        if embed:
            ld(1, row_idx('x', t, T)); ld(2, w_idx('embed', T)); ld(4, tok_idx(t, T))
            A("  embed r1, r2, r4")
        ld(1, row_idx('h', t, T)); ld(2, row_idx('x', t, T)); ld(3, w_idx('ln1', T))
        A("  rmsnorm r1, r2, r3, 0.00001")
        ld(1, row_idx('q', t, T)); ld(2, w_idx('q', T)); ld(3, row_idx('h', t, T))
        A("  matvec r1, r2, r3")
        ld(1, row_idx('k', t, T)); ld(2, w_idx('k', T)); ld(3, row_idx('h', t, T))
        A("  matvec r1, r2, r3")
        ld(1, row_idx('v', t, T)); ld(2, w_idx('v', T)); ld(3, row_idx('h', t, T))
        A("  matvec r1, r2, r3")
    A("  ; rope on Q and on the K block (position offset from the rope cell)")
    ld(1, whole_idx('Q', T)); ld(4, rope_idx(T))
    A("  rope r1, r1, r4, 64")
    ld(1, whole_idx('Kblock', T)); ld(4, rope_idx(T))
    A("  rope r1, r1, r4, 64")
    A("  ; GQA attention over the whole sequence")
    ld(1, whole_idx('attn', T)); ld(2, whole_idx('Q', T)); ld(3, whole_idx('KV', T))
    A(f"  attn r1, r2, r3, {0x400000 | T:#x}")
    for t in range(T):
        A(f"  ; token {t}: o proj, residual, rmsnorm2, mlp, residual")
        ld(1, row_idx('o', t, T)); ld(2, w_idx('o', T)); ld(3, row_idx('attn', t, T))
        A("  matvec r1, r2, r3")
        ld(1, row_idx('x', t, T)); ld(2, row_idx('o', t, T))
        A("  vadd r1, r1, r2")
        ld(1, row_idx('h2', t, T)); ld(2, row_idx('x', t, T)); ld(3, w_idx('ln2', T))
        A("  rmsnorm r1, r2, r3, 0.00001")
        ld(1, row_idx('g', t, T)); ld(2, w_idx('gate', T)); ld(3, row_idx('h2', t, T))
        A("  matvec r1, r2, r3")
        ld(1, row_idx('u', t, T)); ld(2, w_idx('up', T)); ld(3, row_idx('h2', t, T))
        A("  matvec r1, r2, r3")
        ld(1, row_idx('m', t, T)); ld(2, row_idx('g', t, T)); ld(3, row_idx('u', t, T))
        A("  silumul r1, r2, r3")
        ld(1, row_idx('d', t, T)); ld(2, w_idx('down', T)); ld(3, row_idx('m', t, T))
        A("  matvec r1, r2, r3")
        ld(1, row_idx('y', t, T)); ld(2, row_idx('x', t, T)); ld(3, row_idx('d', t, T))
        A("  vadd r1, r2, r3")
    A("  li r1, 0")
    A("  halt r1")
    return "\n".join(L) + "\n"


def main(argv):
    if len(argv) < 3 or len(argv) > 4:
        print(__doc__)
        return 2
    T = int(argv[1])
    assert 1 <= T <= 64, f"T {T} out of range"
    embed = True
    if len(argv) == 4:
        assert argv[3] == "--noemb", f"unknown option {argv[3]!r}"
        embed = False
    open(argv[2], "w").write(gen(T, embed))
    print(f"swgen_layer: T={T}, embed={embed}, {14 * T + 15} args, wrote {argv[2]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
