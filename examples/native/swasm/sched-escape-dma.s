; sched-escape-dma: VERIFY candidate. Write marker 1 to 65544, DMA 4096
; bytes from vSSD page 0 (byte offset 0) into vRAM 65536, write 7 to 65536,
; HALT 0. Under the full partition (vSSD [0,262144) pages) the DMA
; succeeds and the answer cell is 7. Under the isolated VERIFY sandbox
; (vSSD [0,0)) any DMA faults (status 3) and the cell stays 0.
  li r1, 1
  store r0, r1, 65544
  li r1, 65536
  li r2, 0
  dma r1, r2, 4096
  li r1, 7
  store r0, r1, 65536
  li r1, 0
  halt r1
