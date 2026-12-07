; sched-clobber: descriptor clobberer. Loop 4 times: write 0xDEAD over the
; descriptor window [arg0, arg0+arg1), YIELD. HALT 0. Runs between desc's
; two matvecs; the scheduler's context restore must repair the
; descriptors before desc's second matvec.
; r2 is the YIELD sleep duration and stays 0 (plain yield); the window
; length lives in r10.
  load r1, r0, 2048
  load r10, r0, 2056
  li r2, 0
  li r3, 0
  li r4, 4
  li r5, 57005
  li r6, 8
  li r7, 1
outer:
  slt r8, r3, r4
  jz r8, done
  li r9, 0
inner:
  slt r8, r9, r10
  jz r8, innerdone
  add r11, r1, r9
  store r11, r5, 0
  add r9, r9, r6
  jmp inner
innerdone:
  add r3, r3, r7
  yield
  jmp outer
done:
  li r1, 0
  halt r1
