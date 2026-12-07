; sched-eat: night-phase process. A miniature eat: read two args (a at
; 2112 = arg 8, b at 2120 = arg 9), compute (a+b) % 113, write the result
; to scratch cell 65544. HALT 0. No yield: runs to completion in its phase.
  load r4, r0, 2112
  load r5, r0, 2120
  add r6, r4, r5
  li r7, 113
  mod r6, r6, r7
  store r0, r6, 65544
  li r1, 0
  halt r1
