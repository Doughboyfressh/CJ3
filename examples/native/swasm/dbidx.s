; dbidx: database index service (mind layer M1, design §7.3). Slot 2, phase
; always. Args: hash 4 x u64 @2048, index FS start page @2080, entry
; count @2088. DMA the index (64-byte entries) to scratch 131072, scan
; for the hash. Found: write [file-id, offset, length] to 65536/65544/65552,
; HALT 1. Not found: HALT 0. Stateless: the index file is the state.
; r10 = scratch base, r11 = vSSD byte offset, r12 = pages, r13 = count,
; r14 = entry pointer, r15 = remaining, r16-r19 = query hash,
; r20-r23 = entry hash.
  load r16, r0, 2048
  load r17, r0, 2056
  load r18, r0, 2064
  load r19, r0, 2072
  load r13, r0, 2088
  jz r13, notfound
  li r2, 64
  mul r3, r13, r2
  li r2, 4095
  add r3, r3, r2
  li r2, 4096
  div r12, r3, r2
  load r4, r0, 2080
  li r5, 131403
  add r4, r4, r5
  li r5, 4096
  mul r11, r4, r5
  li r10, 131072
  li r6, 0
  li r9, 1
dmaloop:
  li r7, 4096
  mul r8, r6, r7
  add r1, r10, r8
  add r2, r11, r8
  dma r1, r2, 4096
  add r6, r6, r9
  slt r7, r6, r12
  jnz r7, dmaloop
  mov r14, r10
  mov r15, r13
scan:
  load r20, r14, 0
  load r21, r14, 8
  load r22, r14, 16
  load r23, r14, 24
  seq r2, r20, r16
  jz r2, next
  seq r2, r21, r17
  jz r2, next
  seq r2, r22, r18
  jz r2, next
  seq r2, r23, r19
  jz r2, next
  load r3, r14, 32
  li r4, 65536
  store r4, r3, 0
  load r3, r14, 40
  store r4, r3, 8
  load r3, r14, 48
  store r4, r3, 16
  li r1, 1
  halt r1
next:
  li r2, 64
  add r14, r14, r2
  sub r15, r15, r9
  jnz r15, scan
notfound:
  li r1, 0
  halt r1
