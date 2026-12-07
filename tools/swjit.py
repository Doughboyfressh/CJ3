#!/usr/bin/env python3
"""swjit.py — offline assembler for the M3-speed AVX2 JIT kernels.

The kernels are fixed (matvec, memcpy); this tool assembles them with GNU
`as` (no runtime assembler on the machine) and emits:
  - swjit-kernels.json  (audit copy: bytes, offsets, asm source)
  - swjit-kernels.pi.txt (Pi list literal, spliced into examples/native/rt.pi)
The machine only loads these bytes into an RX page and calls them.

Kernel contract (all three): one argument, a pointer to a parameter block,
read at [rsp+8] (the Pi wcallp convention, proven by probe_jit2); return 0
in rax; preserve r15/rbp/rbx/rsp; use unaligned loads/stores (vmovups);
touch only the buffers named in the params block; end with vzeroupper.

  matvec_f32: params [W, X, Y, M, K, ystride] (u64 each).
              Y[i*ystride] = sum_j W[i*K+j]*X[j], f32, FMA, 8 partial sums
              (8 floats each), scalar FMA tail. K=0 stores 0.0.
  matvec_f64: same, but f64 accumulation (4-wide vcvtps2pd + vfmadd231pd,
              scalar vcvtss2sd + vfmadd231sd tail), rounded once to f32.
              Fallback if the f32 variant regresses verification.
  memcpy:     params [dst, src, n] (u64 each). 128 B/iter + 32 B/iter +
              byte tail. dst/src must not overlap.

Usage: python3 tools/swjit.py [--out DIR]
Default out dir: ~/workspace/pi-tensor-path (the evidence dir).
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile

ASM = r"""
    .text
    .globl swjit_matvec_f32
    .globl swjit_memcpy
    .globl swjit_matvec_f64

# ------------------------------------------------------------ matvec (f32)
# Y[i*ystride] = dot(W[i*K..], X), f32 FMA, 8 partial sums.
swjit_matvec_f32:
    movq 8(%rsp), %rdi
    movq 0(%rdi), %rsi        # W
    movq 8(%rdi), %rdx        # X
    movq 16(%rdi), %rcx       # Y
    movq 24(%rdi), %r8        # M
    movq 32(%rdi), %r9        # K
    movq 40(%rdi), %r10       # ystride
    pushq %rbx
    xorq %r11, %r11           # i = 0
.Lmv_row:
    cmpq %r8, %r11
    jae .Lmv_done
    vxorps %ymm0, %ymm0, %ymm0
    vxorps %ymm1, %ymm1, %ymm1
    vxorps %ymm2, %ymm2, %ymm2
    vxorps %ymm3, %ymm3, %ymm3
    vxorps %ymm4, %ymm4, %ymm4
    vxorps %ymm5, %ymm5, %ymm5
    vxorps %ymm6, %ymm6, %ymm6
    vxorps %ymm7, %ymm7, %ymm7
    vxorps %xmm15, %xmm15, %xmm15
    movq %r9, %rdi
    shlq $2, %rdi
    imulq %r11, %rdi
    addq %rsi, %rdi           # rdi = W row ptr
    movq %rdx, %rbx           # rbx = X ptr
    movq %r9, %rax
    andq $-64, %rax
    shlq $2, %rax             # rax = k_main bytes
.Lmv_chunk:
    testq %rax, %rax
    jz .Lmv_tail
    vmovups (%rdi), %ymm8
    vmovups (%rbx), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm0
    vmovups 32(%rdi), %ymm8
    vmovups 32(%rbx), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm1
    vmovups 64(%rdi), %ymm8
    vmovups 64(%rbx), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm2
    vmovups 96(%rdi), %ymm8
    vmovups 96(%rbx), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm3
    vmovups 128(%rdi), %ymm8
    vmovups 128(%rbx), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm4
    vmovups 160(%rdi), %ymm8
    vmovups 160(%rbx), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm5
    vmovups 192(%rdi), %ymm8
    vmovups 192(%rbx), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm6
    vmovups 224(%rdi), %ymm8
    vmovups 224(%rbx), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm7
    addq $256, %rdi
    addq $256, %rbx
    subq $256, %rax
    jmp .Lmv_chunk
.Lmv_tail:
    movq %r9, %rax
    andq $63, %rax            # rax = tail count (0..63)
    testq %rax, %rax
    jz .Lmv_reduce
.Lmv_tail_loop:
    vmovss (%rdi), %xmm9
    vmovss (%rbx), %xmm10
    vfmadd231ss %xmm9, %xmm10, %xmm15
    addq $4, %rdi
    addq $4, %rbx
    decq %rax
    jnz .Lmv_tail_loop
.Lmv_reduce:
    vaddps %ymm1, %ymm0, %ymm0
    vaddps %ymm3, %ymm2, %ymm2
    vaddps %ymm5, %ymm4, %ymm4
    vaddps %ymm7, %ymm6, %ymm6
    vaddps %ymm2, %ymm0, %ymm0
    vaddps %ymm6, %ymm4, %ymm4
    vaddps %ymm4, %ymm0, %ymm0
    vextractf128 $1, %ymm0, %xmm1
    vaddps %xmm1, %xmm0, %xmm0
    vshufps $0x4e, %xmm0, %xmm0, %xmm1
    vaddps %xmm1, %xmm0, %xmm0
    vshufps $0x01, %xmm0, %xmm0, %xmm1
    vaddss %xmm1, %xmm0, %xmm0
    vaddss %xmm15, %xmm0, %xmm0
    movq %r11, %rax
    imulq %r10, %rax
    shlq $2, %rax
    addq %rcx, %rax
    vmovss %xmm0, (%rax)
    incq %r11
    jmp .Lmv_row
.Lmv_done:
    popq %rbx
    vzeroupper
    xorl %eax, %eax
    ret

# ------------------------------------------------------------ memcpy
# params [dst, src, n]. 128 B/iter, then 32 B/iter, then a byte tail.
swjit_memcpy:
    movq 8(%rsp), %rdi
    movq 0(%rdi), %rsi        # dst
    movq 8(%rdi), %rdx        # src
    movq 16(%rdi), %rcx       # n
    xorq %r8, %r8             # offset
    movq %rcx, %rax
    andq $-128, %rax          # end128
.Lmc128:
    cmpq %rax, %r8
    jae .Lmc32
    vmovups (%rdx,%r8), %ymm0
    vmovups 32(%rdx,%r8), %ymm1
    vmovups 64(%rdx,%r8), %ymm2
    vmovups 96(%rdx,%r8), %ymm3
    vmovups %ymm0, (%rsi,%r8)
    vmovups %ymm1, 32(%rsi,%r8)
    vmovups %ymm2, 64(%rsi,%r8)
    vmovups %ymm3, 96(%rsi,%r8)
    addq $128, %r8
    jmp .Lmc128
.Lmc32:
    movq %rcx, %rax
    andq $-32, %rax           # end32
.Lmc32loop:
    cmpq %rax, %r8
    jae .Lmc_tail
    vmovups (%rdx,%r8), %ymm0
    vmovups %ymm0, (%rsi,%r8)
    addq $32, %r8
    jmp .Lmc32loop
.Lmc_tail:
    cmpq %rcx, %r8
    jae .Lmc_done
    movb (%rdx,%r8), %al
    movb %al, (%rsi,%r8)
    incq %r8
    jmp .Lmc_tail
.Lmc_done:
    vzeroupper
    xorl %eax, %eax
    ret

# ------------------------------------------------------------ matvec (f64)
# Same contract as matvec_f32, but f64 accumulation: 4-wide vcvtps2pd +
# vfmadd231pd (8 partial sums of 4 doubles = 32/iter), scalar vcvtss2sd +
# vfmadd231sd tail, rounded once to f32 at the store.
swjit_matvec_f64:
    movq 8(%rsp), %rdi
    movq 0(%rdi), %rsi        # W
    movq 8(%rdi), %rdx        # X
    movq 16(%rdi), %rcx       # Y
    movq 24(%rdi), %r8        # M
    movq 32(%rdi), %r9        # K
    movq 40(%rdi), %r10       # ystride
    pushq %rbx
    xorq %r11, %r11           # i = 0
.Lm6_row:
    cmpq %r8, %r11
    jae .Lm6_done
    vxorpd %ymm0, %ymm0, %ymm0
    vxorpd %ymm1, %ymm1, %ymm1
    vxorpd %ymm2, %ymm2, %ymm2
    vxorpd %ymm3, %ymm3, %ymm3
    vxorpd %ymm4, %ymm4, %ymm4
    vxorpd %ymm5, %ymm5, %ymm5
    vxorpd %ymm6, %ymm6, %ymm6
    vxorpd %ymm7, %ymm7, %ymm7
    vxorpd %xmm15, %xmm15, %xmm15
    movq %r9, %rdi
    shlq $2, %rdi
    imulq %r11, %rdi
    addq %rsi, %rdi           # rdi = W row ptr
    movq %rdx, %rbx           # rbx = X ptr
    movq %r9, %rax
    andq $-32, %rax
    shlq $2, %rax             # rax = k_main bytes
.Lm6_chunk:
    testq %rax, %rax
    jz .Lm6_tail
    vcvtps2pd (%rdi), %ymm8
    vcvtps2pd (%rbx), %ymm9
    vfmadd231pd %ymm8, %ymm9, %ymm0
    vcvtps2pd 16(%rdi), %ymm8
    vcvtps2pd 16(%rbx), %ymm9
    vfmadd231pd %ymm8, %ymm9, %ymm1
    vcvtps2pd 32(%rdi), %ymm8
    vcvtps2pd 32(%rbx), %ymm9
    vfmadd231pd %ymm8, %ymm9, %ymm2
    vcvtps2pd 48(%rdi), %ymm8
    vcvtps2pd 48(%rbx), %ymm9
    vfmadd231pd %ymm8, %ymm9, %ymm3
    vcvtps2pd 64(%rdi), %ymm8
    vcvtps2pd 64(%rbx), %ymm9
    vfmadd231pd %ymm8, %ymm9, %ymm4
    vcvtps2pd 80(%rdi), %ymm8
    vcvtps2pd 80(%rbx), %ymm9
    vfmadd231pd %ymm8, %ymm9, %ymm5
    vcvtps2pd 96(%rdi), %ymm8
    vcvtps2pd 96(%rbx), %ymm9
    vfmadd231pd %ymm8, %ymm9, %ymm6
    vcvtps2pd 112(%rdi), %ymm8
    vcvtps2pd 112(%rbx), %ymm9
    vfmadd231pd %ymm8, %ymm9, %ymm7
    addq $128, %rdi
    addq $128, %rbx
    subq $128, %rax
    jmp .Lm6_chunk
.Lm6_tail:
    movq %r9, %rax
    andq $31, %rax            # rax = tail count (0..31)
    testq %rax, %rax
    jz .Lm6_reduce
.Lm6_tail_loop:
    vmovss (%rdi), %xmm9
    vmovss (%rbx), %xmm10
    vcvtss2sd %xmm9, %xmm9, %xmm9
    vcvtss2sd %xmm10, %xmm10, %xmm10
    vfmadd231sd %xmm9, %xmm10, %xmm15
    addq $4, %rdi
    addq $4, %rbx
    decq %rax
    jnz .Lm6_tail_loop
.Lm6_reduce:
    vaddpd %ymm1, %ymm0, %ymm0
    vaddpd %ymm3, %ymm2, %ymm2
    vaddpd %ymm5, %ymm4, %ymm4
    vaddpd %ymm7, %ymm6, %ymm6
    vaddpd %ymm2, %ymm0, %ymm0
    vaddpd %ymm6, %ymm4, %ymm4
    vaddpd %ymm4, %ymm0, %ymm0
    vextractf128 $1, %ymm0, %xmm1
    vaddpd %xmm1, %xmm0, %xmm0
    vshufpd $1, %xmm0, %xmm0, %xmm1
    vaddsd %xmm1, %xmm0, %xmm0
    vaddsd %xmm15, %xmm0, %xmm0
    vcvtsd2ss %xmm0, %xmm0, %xmm0
    movq %r11, %rax
    imulq %r10, %rax
    shlq $2, %rax
    addq %rcx, %rax
    vmovss %xmm0, (%rax)
    incq %r11
    jmp .Lm6_row
.Lm6_done:
    popq %rbx
    vzeroupper
    xorl %eax, %eax
    ret
"""

KERNELS = ["swjit_matvec_f32", "swjit_memcpy", "swjit_matvec_f64"]


def assemble(tmp):
    src = os.path.join(tmp, "swjit.s")
    obj = os.path.join(tmp, "swjit.o")
    binp = os.path.join(tmp, "swjit.bin")
    open(src, "w").write(ASM)
    subprocess.run(["as", src, "-o", obj], check=True)
    subprocess.run(["objcopy", "-O", "binary", "--only-section=.text", obj, binp],
                   check=True)
    data = open(binp, "rb").read()
    nm = subprocess.run(["nm", obj], capture_output=True, text=True, check=True).stdout
    offs = {}
    for line in nm.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[2] in KERNELS:
            offs[parts[2]] = int(parts[0], 16)
    assert set(offs) == set(KERNELS), f"nm: {nm}"
    assert len(data) <= 4096, f".text {len(data)} > one page"
    return data, offs


def pi_literal(data):
    # 16 bytes per line, Pi list literal.
    lines = []
    for i in range(0, len(data), 16):
        chunk = data[i:i + 16]
        lines.append("  " + ", ".join(str(b) for b in chunk) + ",")
    return "[\n" + "\n".join(lines) + "\n]"


def main(argv):
    outdir = os.path.expanduser("~/workspace/pi-tensor-path")
    if "--out" in argv:
        outdir = argv[argv.index("--out") + 1]
    with tempfile.TemporaryDirectory() as tmp:
        data, offs = assemble(tmp)
    info = {
        "asm_sha256": hashlib.sha256(ASM.encode()).hexdigest(),
        "bytes_sha256": hashlib.sha256(data).hexdigest(),
        "total_bytes": len(data),
        "kernels": {k: {"offset": offs[k],
                        "bytes": list(data[offs[k]:offs[k2] if k2 else len(data)])}
                    for k, k2 in zip(KERNELS, KERNELS[1:] + [None])},
    }
    # per-kernel byte lists (end of one kernel = start of the next)
    ends = [offs[k] for k in KERNELS[1:]] + [len(data)]
    for k, e in zip(KERNELS, ends):
        info["kernels"][k]["bytes"] = list(data[offs[k]:e])
        info["kernels"][k]["size"] = e - offs[k]
    json.dump(info, open(os.path.join(outdir, "swjit-kernels.json"), "w"), indent=1)
    snippet = (
        "# Kernel bytes: pre-assembled AVX2, generated by tools/swjit.py\n"
        "# (see ~/workspace/pi-tensor-path/swjit-kernels.json for the audit\n"
        "# copy). Page layout: matvec_f32 at 0, memcpy at "
        f"{offs['swjit_memcpy']}, matvec_f64 at {offs['swjit_matvec_f64']}.\n"
        "skill rt_jit_matvec_off() -> Any { return 0 }\n"
        f"skill rt_jit_memcpy_off() -> Any {{ return {offs['swjit_memcpy']} }}\n"
        f"skill rt_jit_f64_off() -> Any {{ return {offs['swjit_matvec_f64']} }}\n"
        f"skill rt_jit_nbytes() -> Any {{ return {len(data)} }}\n"
        "skill rt_jit_bytes() -> Any {\n"
        "  return " + pi_literal(data) + "\n"
        "}\n"
    )
    open(os.path.join(outdir, "swjit-kernels.pi.txt"), "w").write(snippet)
    print(f"assembled {len(data)} bytes: " +
          ", ".join(f"{k}@{offs[k]}({ends[i]-offs[k]}B)"
                    for i, k in enumerate(KERNELS)))
    print(f"bytes sha256: {info['bytes_sha256']}")
    print(f"wrote {outdir}/swjit-kernels.json and swjit-kernels.pi.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
