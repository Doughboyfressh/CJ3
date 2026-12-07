; sched-good: a well-behaved VERIFY candidate. Write 7 to 65536, HALT 0.
; Passes both the full partition and the isolated VERIFY sandbox.
  li r1, 7
  store r0, r1, 65536
  li r1, 0
  halt r1
