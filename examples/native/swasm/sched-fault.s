; sched-fault: write marker 1 to scratch 65544, then LOAD from the system
; region (0x10000000 = 268435456), which is outside every partition
; interval and must fault (status 3). HALT is never reached.
  li r1, 1
  store r0, r1, 65544
  li r1, 268435456
  load r2, r1, 0
  li r1, 0
  halt r1
