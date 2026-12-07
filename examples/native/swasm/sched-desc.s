; sched-desc: descriptor-switch test. matvec into Y1, YIELD, rewrite the
; ydesc base to Y2, matvec into Y2, HALT 0. Args: ydesc at 2048, Wdesc at
; 2056, xdesc at 2064, Y1 base at 2072, Y2 base at 2080. The scheduler
; must restore the descriptors after the clobberer runs between the
; matvecs, so Y1 == Y2.
; r2 is the YIELD sleep duration and is set to 0 before YIELD; the
; descriptor addresses live in r10/r11 so they survive the yield.
  load r1, r0, 2048
  load r10, r0, 2056
  load r11, r0, 2064
  matvec r1, r10, r11
  li r2, 0
  yield
  load r4, r0, 2080
  store r1, r4, 0
  matvec r1, r10, r11
  li r1, 0
  halt r1
