; sched-night: night-phase process. A miniature replay: a 3-entry integer
; trace from the args (x0,x1,x2 at 2048,2056,2064; expected next e0,e1,e2
; at 2072,2080,2088; policy multiplier m at 2096). Per entry,
; next = (x*m+1) % 113; score = matches. Writes the score to scratch cell
; 65536. HALT 0. No yield: runs to completion in its phase.
  li r1, 0
  li r2, 0
  li r3, 3
  load r4, r0, 2096
  li r5, 113
  li r6, 1
loop:
  slt r7, r2, r3
  jz r7, done
  li r7, 8
  mul r7, r2, r7
  li r8, 2048
  add r7, r7, r8
  load r8, r7, 0
  mul r9, r8, r4
  add r9, r9, r6
  mod r9, r9, r5
  li r7, 8
  mul r7, r2, r7
  li r8, 2072
  add r7, r7, r8
  load r8, r7, 0
  seq r7, r9, r8
  jz r7, next
  add r1, r1, r6
next:
  add r2, r2, r6
  jmp loop
done:
  store r0, r1, 65536
  li r1, 0
  halt r1
