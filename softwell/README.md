# Softwell

This TypeScript model runs a subset of Pi for the [example programs](pi/).
Pi chat and Mind use the [native runtime](../docs/softwell.md#what-runs-where)
on Linux and Windows. The two implementations have different memory limits.

| Implementation | Virtual RAM | Virtual SSD | Tensor memory |
|---|---:|---:|---:|
| [TypeScript model](src/board.ts) | 64 KiB | 8 MiB | 4 KiB |
| [Native Pi runtime](../examples/native/rt.pi) | 512 MiB | 1 GiB | 16 KiB |

## How the TypeScript model counts cycles

The [board](src/board.ts) loads the program from 4 KiB SSD pages at four bytes
per cycle. The program and its allocations must fit in RAM. A 1,684-byte
program takes 421 cycles to load. Transferring the same bytes on the 32-byte
bus takes 53 cycles.

Each Pi statement outside a GPU kernel advances the clock by one cycle.
During a launch the CPU waits while the [chip](src/chip.ts) counts bus
transfers and stalls. The result reports total cycles, GPU cycles and bytes
moved. These counts describe the simulation.

The high-level `tc_gemm`, `tc_reduce` and `tc_attn` helpers charge their
estimated phase costs to the same clock. They do not issue bus transfers.
The total is always the sum of SSD page-in cycles, CPU statements and GPU
cycles. Run `node --test softwell/timing.test.mjs` from the repository root
with Node 24 to check that accounting.

A `gpu for` launch assigns each thread a dot product (`pi_dot`) or a tile of
up to 4 × 4 outputs (`pi_mma`). Up to 256 tiles share one wave. The launch
writes each distinct operand once. Tensor memory reuses a shared operand
until it is evicted, starting with the least recently used. Vectors longer
than 1,024 floats bypass that cache.

The model's `pi.mma.block8.f32` instruction groups values in blocks of eight.
The B300 comparison uses the same products in blocks of 16. The
[quantizer](src/nvfp4.ts) computes the residual and a triangle inequality bound.

For the native kernel catalog and allocator return codes, see the
[Pi language guide](../LANGUAGE.md#softwell-targets).

| Path | What |
|---|---|
| `src/board.ts` | CPU, RAM, SSD, the page-in |
| `src/chip.ts` | bus, the shared clock, TMEM, the PTX interpreter, the wave |
| `src/nvfp4.ts` | block-8 quantizer and the residual bound |
| `src/pi.ts` | the Pi subset that launches the chip |
| `src/samples.ts` | GEMM, attention, reduce |
| `pi/` | those programs as Pi |
