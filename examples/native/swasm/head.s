; head.s — final RMSNorm + lm_head for smollm.sw (M3).
; Args (driver fills 0..4): 0 = hn desc (576, scratch), 1 = y_last desc (576),
; 2 = lnf weight desc (576), 3 = embed table desc (49152x576), 4 = logits desc (49152).
; hn = rmsnorm(y_last, lnf, 1e-5); logits = embed . hn  (lm_head is tied).
  load r1, r0, 2048
  load r2, r0, 2056
  load r3, r0, 2064
  rmsnorm r1, r2, r3, 0.00001
  load r1, r0, 2080
  load r2, r0, 2072
  load r3, r0, 2048
  matvec r1, r2, r3
  li r1, 0
  halt r1
