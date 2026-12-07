; sched-sleep: write [pid, tick] to the shared log, sleep 3 ticks
; (YIELD with r2=3), write [pid, tick] again, HALT 0. The partner
; (alt-b) must write entries while this process sleeps.
  li r1, 3
  load r6, r0, 4096
  li r7, 16
  mul r7, r6, r7
  li r8, 4112
  add r7, r7, r8
  store r7, r1, 0
  load r9, r0, 8192
  li r8, 8
  add r7, r7, r8
  store r7, r9, 0
  li r8, 1
  add r6, r6, r8
  store r0, r6, 4096
  li r2, 3
  yield
  load r6, r0, 4096
  li r7, 16
  mul r7, r6, r7
  li r8, 4112
  add r7, r7, r8
  store r7, r1, 0
  load r9, r0, 8192
  li r8, 8
  add r7, r7, r8
  store r7, r9, 0
  li r8, 1
  add r6, r6, r8
  store r0, r6, 4096
  li r1, 0
  halt r1
