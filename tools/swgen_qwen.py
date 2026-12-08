#!/usr/bin/env python3
"""swgen_qwen.py — one Qwen2 decoder block as Softwell assembly.

Usage: python3 tools/swgen_qwen.py T D out.s
T = new tokens this program consumes. D = head dimension (the rope and attn
immediates). The driver owns the widths: hidden, heads, kv heads, ffn, and
the cache capacity live in the descriptors, not in this program.

Qwen2 is the SmolLM layer plus three things that layer does not do:
  q, k, and v each get a bias added after the matvec (o and the MLP do not);
  RMSNorm eps is 1e-6;
  RoPE's theta is the integer at vRAM 3916 (0 still means 10000).

No embedding. The driver points the k and v row descriptors at the cache
slots for positions qpos .. qpos+T-1, and points Kblock at those same new
key rows so rope sees only them. The KV descriptor is the whole cache.
Attn reads qpos from vRAM 3900, the same cell the rope argument points at.

Args, T of each row kind, then the weights, then the wholes, then the rope
cell address. Total 13*T + 17.
  rows:    x h q k v attn o h2 g u m d y
  weights: ln1 q k v o ln2 gate up down bq bk bv
  wholes:  Q KV attn Kblock
  rope:    address of the position cell (vRAM 3900 in the driver)
"""
import sys

ARGS_BASE = 2048
ROW_KINDS = ["x", "h", "q", "k", "v", "attn", "o", "h2", "g", "u", "m", "d", "y"]
WEIGHTS = ["ln1", "q", "k", "v", "o", "ln2", "gate", "up", "down", "bq", "bk", "bv"]
WHOLE = ["Q", "KV", "attn", "Kblock"]


def row_idx(kind, t, T):
    return ROW_KINDS.index(kind) * T + t


def w_idx(name, T):
    return 13 * T + WEIGHTS.index(name)


def whole_idx(name, T):
    return 13 * T + len(WEIGHTS) + WHOLE.index(name)


def rope_idx(T):
    return 13 * T + len(WEIGHTS) + len(WHOLE)


def arg(i):
    return ARGS_BASE + 8 * i


def gen(T, D):
    L = []
    A = L.append
    A(f"; qwen2: one decoder block, T={T}, head dim {D}. No embed.")
    A("; Biases on q, k, v. eps 1e-6. RoPE theta is vRAM 3916 (0 = 10000).")
    A("; Args: see tools/swgen_qwen.py. r0 = 0.")

    def ld(r, i):
        A(f"  load r{r}, r0, {arg(i)}")

    for t in range(T):
        A(f"  ; token {t}: rmsnorm, q/k/v, bias")
        ld(1, row_idx("h", t, T))
        ld(2, row_idx("x", t, T))
        ld(3, w_idx("ln1", T))
        A("  rmsnorm r1, r2, r3, 0.000001")
        ld(1, row_idx("q", t, T))
        ld(2, w_idx("q", T))
        ld(3, row_idx("h", t, T))
        A("  matvec r1, r2, r3")
        ld(2, w_idx("bq", T))
        A("  vadd r1, r1, r2")
        ld(1, row_idx("k", t, T))
        ld(2, w_idx("k", T))
        ld(3, row_idx("h", t, T))
        A("  matvec r1, r2, r3")
        ld(2, w_idx("bk", T))
        A("  vadd r1, r1, r2")
        ld(1, row_idx("v", t, T))
        ld(2, w_idx("v", T))
        ld(3, row_idx("h", t, T))
        A("  matvec r1, r2, r3")
        ld(2, w_idx("bv", T))
        A("  vadd r1, r1, r2")
    A("  ; rope on the new Q rows and the new K rows")
    ld(1, whole_idx("Q", T))
    ld(4, rope_idx(T))
    A(f"  rope r1, r1, r4, {D}")
    ld(1, whole_idx("Kblock", T))
    ld(4, rope_idx(T))
    A(f"  rope r1, r1, r4, {D}")
    A("  ; GQA over the cache. imm is (head_dim << 16) | T")
    ld(1, whole_idx("attn", T))
    ld(2, whole_idx("Q", T))
    ld(3, whole_idx("KV", T))
    A(f"  attn r1, r2, r3, 0x{(D << 16) | T:x}")
    for t in range(T):
        A(f"  ; token {t}: o proj, residual, mlp, residual")
        ld(1, row_idx("o", t, T))
        ld(2, w_idx("o", T))
        ld(3, row_idx("attn", t, T))
        A("  matvec r1, r2, r3")
        ld(1, row_idx("x", t, T))
        ld(2, row_idx("o", t, T))
        A("  vadd r1, r1, r2")
        ld(1, row_idx("h2", t, T))
        ld(2, row_idx("x", t, T))
        ld(3, w_idx("ln2", T))
        A("  rmsnorm r1, r2, r3, 0.000001")
        ld(1, row_idx("g", t, T))
        ld(2, w_idx("gate", T))
        ld(3, row_idx("h2", t, T))
        A("  matvec r1, r2, r3")
        ld(1, row_idx("u", t, T))
        ld(2, w_idx("up", T))
        ld(3, row_idx("h2", t, T))
        A("  matvec r1, r2, r3")
        ld(1, row_idx("m", t, T))
        ld(2, row_idx("g", t, T))
        ld(3, row_idx("u", t, T))
        A("  silumul r1, r2, r3")
        ld(1, row_idx("d", t, T))
        ld(2, w_idx("down", T))
        ld(3, row_idx("m", t, T))
        A("  matvec r1, r2, r3")
        ld(1, row_idx("y", t, T))
        ld(2, row_idx("x", t, T))
        ld(3, row_idx("d", t, T))
        A("  vadd r1, r2, r3")
    A("  li r1, 0")
    A("  halt r1")
    return "\n".join(L) + "\n"


def main(argv):
    if len(argv) != 4:
        print(__doc__)
        return 2
    T = int(argv[1])
    D = int(argv[2])
    if not (1 <= T <= 64 and 2 <= D <= 256 and D % 2 == 0):
        print(f"swgen_qwen: bad T={T} D={D}", file=sys.stderr)
        return 2
    open(argv[3], "w").write(gen(T, D))
    print(f"swgen_qwen: T={T}, D={D}, {13 * T + 17} args, wrote {argv[3]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
