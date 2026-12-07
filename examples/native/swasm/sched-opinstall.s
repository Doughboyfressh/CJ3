; sched-opinstall: INSTALL opcode test. Args: entry at 2048, cert address
; at 2056. install r3, r1, r2; store the 0/1 gate result to 65536; HALT 0.
; The gate passes iff the last VERIFY passed for this cert's hash.
  load r1, r0, 2048
  load r2, r0, 2056
  install r3, r1, r2
  store r0, r3, 65536
  li r1, 0
  halt r1
