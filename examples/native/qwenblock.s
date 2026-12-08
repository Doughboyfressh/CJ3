; qwen2: one decoder block, T=1, head dim 4. No embed.
; Biases on q, k, v. eps 1e-6. RoPE theta is vRAM 3916 (0 = 10000).
; Args: see tools/swgen_qwen.py. r0 = 0.
  ; token 0: rmsnorm, q/k/v, bias
  load r1, r0, 2056
  load r2, r0, 2048
  load r3, r0, 2152
  rmsnorm r1, r2, r3, 0.000001
  load r1, r0, 2064
  load r2, r0, 2160
  load r3, r0, 2056
  matvec r1, r2, r3
  load r2, r0, 2224
  vadd r1, r1, r2
  load r1, r0, 2072
  load r2, r0, 2168
  load r3, r0, 2056
  matvec r1, r2, r3
  load r2, r0, 2232
  vadd r1, r1, r2
  load r1, r0, 2080
  load r2, r0, 2176
  load r3, r0, 2056
  matvec r1, r2, r3
  load r2, r0, 2240
  vadd r1, r1, r2
  ; rope on the new Q rows and the new K rows
  load r1, r0, 2248
  load r4, r0, 2280
  rope r1, r1, r4, 4
  load r1, r0, 2272
  load r4, r0, 2280
  rope r1, r1, r4, 4
  ; GQA over the cache. imm is (head_dim << 16) | T
  load r1, r0, 2264
  load r2, r0, 2248
  load r3, r0, 2256
  attn r1, r2, r3, 0x40001
  ; token 0: o proj, residual, mlp, residual
  load r1, r0, 2096
  load r2, r0, 2184
  load r3, r0, 2088
  matvec r1, r2, r3
  load r1, r0, 2048
  load r2, r0, 2096
  vadd r1, r1, r2
  load r1, r0, 2104
  load r2, r0, 2048
  load r3, r0, 2192
  rmsnorm r1, r2, r3, 0.000001
  load r1, r0, 2112
  load r2, r0, 2200
  load r3, r0, 2104
  matvec r1, r2, r3
  load r1, r0, 2120
  load r2, r0, 2208
  load r3, r0, 2104
  matvec r1, r2, r3
  load r1, r0, 2128
  load r2, r0, 2112
  load r3, r0, 2120
  silumul r1, r2, r3
  load r1, r0, 2136
  load r2, r0, 2216
  load r3, r0, 2128
  matvec r1, r2, r3
  load r1, r0, 2144
  load r2, r0, 2048
  load r3, r0, 2136
  vadd r1, r2, r3
  li r1, 0
  halt r1
