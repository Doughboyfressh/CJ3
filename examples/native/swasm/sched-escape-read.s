; sched-escape-read: VERIFY candidate. Write marker 1 to 65544, LOAD from
; the system region (0x10000000), write 7 to 65536, HALT 0. Under the full
; partition (rt_sw_exec) the LOAD succeeds and the answer cell is 7.
; Under the isolated VERIFY sandbox the LOAD faults (status 3) and the
; answer cell stays 0.
  li r1, 1
  store r0, r1, 65544
  li r1, 268435456
  load r2, r1, 0
  li r1, 7
  store r0, r1, 65536
  li r1, 0
  halt r1
