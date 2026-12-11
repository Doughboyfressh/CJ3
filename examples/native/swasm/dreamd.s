; dreamd: the dream daemon (mind layer M4, design §5). Slot 1, phase night.
; Mode in args word 0. Mode 0 (next-candidate): arg 1 = remaining
; try-budget @2056, arg 2 = dream.q FS start page @2064, arg 3 = record
; count @2072. DMA dream.q (24-byte records [id, divday, estcost]) to
; scratch 131072, insertion-sort by estcost (stable: equal estcosts keep
; file order), pick the cheapest fitting the remaining budget, log
; [issued-id, remaining-after] to the log window (count @4096, entries
; 16 bytes @4112+16i), HALT r1 = id, or r1 = 0 when nothing fits (the
; queue is empty or the remaining budget cannot cover the cheapest
; remaining estcost). Mode 1 (cache-lookup): hash 4 x u64 @2064..2088,
; cache.idx FS start page @2096, entry count @2104. DMA cache.idx
; (64-byte entries) to scratch, scan for the hash; found: [file-id,
; offset, length] @65536/65544/65552, HALT 1; not found: HALT 0.
; Stateless: the queue file, the cache table, and the log window are
; the state; a respawn loses nothing. r0 = 0 base, r10 = scratch base,
; r11 = vSSD offset, r12 = pages, r13 = count, r14 = sort index / scan
; pointer, r15 = sort j+1 / scan remaining, r16 = remaining budget
; (mode 0) / hash word 0 (mode 1), r17-r19 = hash words 1-3 (mode 1),
; r20-r22 = sort key / entry hash, r23 = entry hash word 3.
  li r0, 0
  load r2, r0, 2048
  li r3, 1
  seq r4, r2, r3
  jnz r4, mode1
  li r3, 0
  seq r4, r2, r3
  jz r4, none
  load r16, r0, 2056
  load r13, r0, 2072
  jz r13, none
  li r2, 24
  mul r3, r13, r2
  li r2, 4095
  add r3, r3, r2
  li r2, 4096
  div r12, r3, r2
  load r4, r0, 2064
  li r5, 131403
  add r4, r4, r5
  li r5, 4096
  mul r11, r4, r5
  li r10, 131072
  li r6, 0
  li r9, 1
dma0:
  li r7, 4096
  mul r8, r6, r7
  add r1, r10, r8
  add r2, r11, r8
  dma r1, r2, 4096
  add r6, r6, r9
  slt r7, r6, r12
  jnz r7, dma0
  li r14, 1
sort_outer:
  slt r2, r14, r13
  jz r2, sort_done
  li r2, 24
  mul r3, r14, r2
  add r3, r3, r10
  load r20, r3, 0
  load r21, r3, 8
  load r22, r3, 16
  mov r5, r14
sort_inner:
  slt r2, r0, r5
  jz r2, sort_insert
  li r2, 1
  sub r6, r5, r2
  li r2, 24
  mul r3, r6, r2
  add r3, r3, r10
  load r7, r3, 16
  slt r2, r7, r22
  jnz r2, sort_insert
  seq r2, r7, r22
  jnz r2, sort_insert
  load r7, r3, 0
  load r8, r3, 8
  load r9, r3, 16
  li r2, 24
  mul r3, r5, r2
  add r3, r3, r10
  store r3, r7, 0
  store r3, r8, 8
  store r3, r9, 16
  li r2, 1
  sub r5, r5, r2
  jmp sort_inner
sort_insert:
  li r2, 24
  mul r3, r5, r2
  add r3, r3, r10
  store r3, r20, 0
  store r3, r21, 8
  store r3, r22, 16
  li r2, 1
  add r14, r14, r2
  jmp sort_outer
sort_done:
  load r2, r10, 16
  slt r3, r16, r2
  jnz r3, none
  load r1, r10, 0
  sub r3, r16, r2
  load r6, r0, 4096
  li r7, 16
  mul r7, r6, r7
  li r8, 4112
  add r7, r7, r8
  store r7, r1, 0
  store r7, r3, 8
  li r8, 1
  add r6, r6, r8
  store r0, r6, 4096
  halt r1
none:
  li r1, 0
  halt r1
mode1:
  load r16, r0, 2064
  load r17, r0, 2072
  load r18, r0, 2080
  load r19, r0, 2088
  load r13, r0, 2104
  jz r13, notfound
  li r2, 64
  mul r3, r13, r2
  li r2, 4095
  add r3, r3, r2
  li r2, 4096
  div r12, r3, r2
  load r4, r0, 2096
  li r5, 131403
  add r4, r4, r5
  li r5, 4096
  mul r11, r4, r5
  li r10, 131072
  li r6, 0
  li r9, 1
dma1:
  li r7, 4096
  mul r8, r6, r7
  add r1, r10, r8
  add r2, r11, r8
  dma r1, r2, 4096
  add r6, r6, r9
  slt r7, r6, r12
  jnz r7, dma1
  mov r14, r10
  mov r15, r13
scan1:
  load r20, r14, 0
  load r21, r14, 8
  load r22, r14, 16
  load r23, r14, 24
  seq r2, r20, r16
  jz r2, next1
  seq r2, r21, r17
  jz r2, next1
  seq r2, r22, r18
  jz r2, next1
  seq r2, r23, r19
  jz r2, next1
  load r3, r14, 32
  li r4, 65536
  store r4, r3, 0
  load r3, r14, 40
  store r4, r3, 8
  load r3, r14, 48
  store r4, r3, 16
  li r1, 1
  halt r1
next1:
  li r2, 64
  add r14, r14, r2
  sub r15, r15, r9
  jnz r15, scan1
notfound:
  li r1, 0
  halt r1
