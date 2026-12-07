; libllama: one SmolLM transformer layer, T=4 tokens (M2).
; Args-block contract: see swgen_layer.py header and swlayer.pi.
; r0 = 0. r1..r3 hold descriptor addresses; r4 holds a cell address.
  ; token 0: embed, rmsnorm, q/k/v projections
  load r1, r0, 2048
  load r2, r0, 2464
  load r4, r0, 2576
  embed r1, r2, r4
  load r1, r0, 2080
  load r2, r0, 2048
  load r3, r0, 2472
  rmsnorm r1, r2, r3, 0.00001
  load r1, r0, 2112
  load r2, r0, 2480
  load r3, r0, 2080
  matvec r1, r2, r3
  load r1, r0, 2144
  load r2, r0, 2488
  load r3, r0, 2080
  matvec r1, r2, r3
  load r1, r0, 2176
  load r2, r0, 2496
  load r3, r0, 2080
  matvec r1, r2, r3
  ; token 1: embed, rmsnorm, q/k/v projections
  load r1, r0, 2056
  load r2, r0, 2464
  load r4, r0, 2584
  embed r1, r2, r4
  load r1, r0, 2088
  load r2, r0, 2056
  load r3, r0, 2472
  rmsnorm r1, r2, r3, 0.00001
  load r1, r0, 2120
  load r2, r0, 2480
  load r3, r0, 2088
  matvec r1, r2, r3
  load r1, r0, 2152
  load r2, r0, 2488
  load r3, r0, 2088
  matvec r1, r2, r3
  load r1, r0, 2184
  load r2, r0, 2496
  load r3, r0, 2088
  matvec r1, r2, r3
  ; token 2: embed, rmsnorm, q/k/v projections
  load r1, r0, 2064
  load r2, r0, 2464
  load r4, r0, 2592
  embed r1, r2, r4
  load r1, r0, 2096
  load r2, r0, 2064
  load r3, r0, 2472
  rmsnorm r1, r2, r3, 0.00001
  load r1, r0, 2128
  load r2, r0, 2480
  load r3, r0, 2096
  matvec r1, r2, r3
  load r1, r0, 2160
  load r2, r0, 2488
  load r3, r0, 2096
  matvec r1, r2, r3
  load r1, r0, 2192
  load r2, r0, 2496
  load r3, r0, 2096
  matvec r1, r2, r3
  ; token 3: embed, rmsnorm, q/k/v projections
  load r1, r0, 2072
  load r2, r0, 2464
  load r4, r0, 2600
  embed r1, r2, r4
  load r1, r0, 2104
  load r2, r0, 2072
  load r3, r0, 2472
  rmsnorm r1, r2, r3, 0.00001
  load r1, r0, 2136
  load r2, r0, 2480
  load r3, r0, 2104
  matvec r1, r2, r3
  load r1, r0, 2168
  load r2, r0, 2488
  load r3, r0, 2104
  matvec r1, r2, r3
  load r1, r0, 2200
  load r2, r0, 2496
  load r3, r0, 2104
  matvec r1, r2, r3
  ; rope on Q and on the K block (position offset from the rope cell)
  load r1, r0, 2544
  load r4, r0, 2608
  rope r1, r1, r4, 64
  load r1, r0, 2568
  load r4, r0, 2608
  rope r1, r1, r4, 64
  ; GQA attention over the whole sequence
  load r1, r0, 2560
  load r2, r0, 2544
  load r3, r0, 2552
  attn r1, r2, r3, 0x400004
  ; token 0: o proj, residual, rmsnorm2, mlp, residual
  load r1, r0, 2240
  load r2, r0, 2504
  load r3, r0, 2208
  matvec r1, r2, r3
  load r1, r0, 2048
  load r2, r0, 2240
  vadd r1, r1, r2
  load r1, r0, 2272
  load r2, r0, 2048
  load r3, r0, 2512
  rmsnorm r1, r2, r3, 0.00001
  load r1, r0, 2304
  load r2, r0, 2520
  load r3, r0, 2272
  matvec r1, r2, r3
  load r1, r0, 2336
  load r2, r0, 2528
  load r3, r0, 2272
  matvec r1, r2, r3
  load r1, r0, 2368
  load r2, r0, 2304
  load r3, r0, 2336
  silumul r1, r2, r3
  load r1, r0, 2400
  load r2, r0, 2536
  load r3, r0, 2368
  matvec r1, r2, r3
  load r1, r0, 2432
  load r2, r0, 2048
  load r3, r0, 2400
  vadd r1, r2, r3
  ; token 1: o proj, residual, rmsnorm2, mlp, residual
  load r1, r0, 2248
  load r2, r0, 2504
  load r3, r0, 2216
  matvec r1, r2, r3
  load r1, r0, 2056
  load r2, r0, 2248
  vadd r1, r1, r2
  load r1, r0, 2280
  load r2, r0, 2056
  load r3, r0, 2512
  rmsnorm r1, r2, r3, 0.00001
  load r1, r0, 2312
  load r2, r0, 2520
  load r3, r0, 2280
  matvec r1, r2, r3
  load r1, r0, 2344
  load r2, r0, 2528
  load r3, r0, 2280
  matvec r1, r2, r3
  load r1, r0, 2376
  load r2, r0, 2312
  load r3, r0, 2344
  silumul r1, r2, r3
  load r1, r0, 2408
  load r2, r0, 2536
  load r3, r0, 2376
  matvec r1, r2, r3
  load r1, r0, 2440
  load r2, r0, 2056
  load r3, r0, 2408
  vadd r1, r2, r3
  ; token 2: o proj, residual, rmsnorm2, mlp, residual
  load r1, r0, 2256
  load r2, r0, 2504
  load r3, r0, 2224
  matvec r1, r2, r3
  load r1, r0, 2064
  load r2, r0, 2256
  vadd r1, r1, r2
  load r1, r0, 2288
  load r2, r0, 2064
  load r3, r0, 2512
  rmsnorm r1, r2, r3, 0.00001
  load r1, r0, 2320
  load r2, r0, 2520
  load r3, r0, 2288
  matvec r1, r2, r3
  load r1, r0, 2352
  load r2, r0, 2528
  load r3, r0, 2288
  matvec r1, r2, r3
  load r1, r0, 2384
  load r2, r0, 2320
  load r3, r0, 2352
  silumul r1, r2, r3
  load r1, r0, 2416
  load r2, r0, 2536
  load r3, r0, 2384
  matvec r1, r2, r3
  load r1, r0, 2448
  load r2, r0, 2064
  load r3, r0, 2416
  vadd r1, r2, r3
  ; token 3: o proj, residual, rmsnorm2, mlp, residual
  load r1, r0, 2264
  load r2, r0, 2504
  load r3, r0, 2232
  matvec r1, r2, r3
  load r1, r0, 2072
  load r2, r0, 2264
  vadd r1, r1, r2
  load r1, r0, 2296
  load r2, r0, 2072
  load r3, r0, 2512
  rmsnorm r1, r2, r3, 0.00001
  load r1, r0, 2328
  load r2, r0, 2520
  load r3, r0, 2296
  matvec r1, r2, r3
  load r1, r0, 2360
  load r2, r0, 2528
  load r3, r0, 2296
  matvec r1, r2, r3
  load r1, r0, 2392
  load r2, r0, 2328
  load r3, r0, 2360
  silumul r1, r2, r3
  load r1, r0, 2424
  load r2, r0, 2536
  load r3, r0, 2392
  matvec r1, r2, r3
  load r1, r0, 2456
  load r2, r0, 2072
  load r3, r0, 2424
  vadd r1, r2, r3
  li r1, 0
  halt r1
