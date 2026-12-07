; swops: executor test for the M4 vCPU opcodes (0x0D-0x16).
; Computes known values, stores them to vRAM cells at 65536.., halts 0.
; Cells: 0 AND, 1 OR, 2 XOR, 3 SHL, 4 SHR, 5 DIV, 6 MOD,
;        7 DIV(-7,2) floor, 8 MOD(-7,2) floor, 9 SLT, 10 SEQ,
;        11 loop sum 1..10, 12 JNZ-taken, 13 JZ-taken.
; Expected: 15 255 240 1024 256 14 2 -4 1 1 0 55 99 77
  li r1, 255
  li r2, 15
  and r3, r1, r2
  store r0, r3, 65536
  or r3, r1, r2
  store r0, r3, 65544
  xor r3, r1, r2
  store r0, r3, 65552
  li r1, 1
  li r2, 10
  shl r3, r1, r2
  store r0, r3, 65560
  li r1, 1024
  li r2, 2
  shr r3, r1, r2
  store r0, r3, 65568
  li r1, 100
  li r2, 7
  div r3, r1, r2
  store r0, r3, 65576
  mod r3, r1, r2
  store r0, r3, 65584
  li r1, -7
  li r2, 2
  div r3, r1, r2
  store r0, r3, 65592
  mod r3, r1, r2
  store r0, r3, 65600
  li r1, 3
  li r2, 5
  slt r3, r1, r2
  store r0, r3, 65608
  seq r3, r1, r2
  store r0, r3, 65616
  li r4, 0
  li r5, 1
  li r6, 10
  li r7, 1
loop:
  slt r3, r6, r5
  jnz r3, done
  add r4, r4, r5
  add r5, r5, r7
  jmp loop
done:
  store r0, r4, 65624
  li r3, 1
  li r4, 99
  jnz r3, skip1
  li r4, 0
skip1:
  store r0, r4, 65632
  li r3, 0
  li r4, 77
  jz r3, skip2
  li r4, 0
skip2:
  store r0, r4, 65640
  li r1, 0
  halt r1
