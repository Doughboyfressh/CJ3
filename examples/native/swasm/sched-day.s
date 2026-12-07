; sched-day: day-phase process (pid 1). Same shape as alt-a: loop 6 times,
; write [pid, tick] to the shared log, YIELD, HALT 0. Only runnable while
; the control block phase is day (phase mask 1).
; r2 is the YIELD sleep duration and stays 0 (plain yield); the loop
; counter lives in r10.
  li r1, 1
  li r2, 0
  li r3, 6
  li r10, 0
  li r4, 1
loop:
  slt r5, r10, r3
  jz r5, done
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
  add r10, r10, r8
  yield
  jmp loop
done:
  li r1, 0
  halt r1
