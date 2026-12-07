; sched-opverify: VERIFY opcode test. Args: entry at 2048, cert address at
; 2056. verify r3, r1, r2; store the 0/1 result to 65536; HALT 0.
  load r1, r0, 2048
  load r2, r0, 2056
  verify r3, r1, r2
  store r0, r3, 65536
  li r1, 0
  halt r1
