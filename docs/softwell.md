# Softwell execution and checkpoints

Start `./pi` or `pi.cmd`. Try these commands in the same chat.

```text
Optimize Softwell
Softwell optimization status
Investigate orchard
Probe result 0
Probe result 1
Why?
Rollback Softwell optimization
Probe status
```

The orchard answer is **harvest week 35**. The first command learns the
question strategy if necessary and tests alternative ways to run it.
Rollback removes the execution choice and cancels a pending investigation.
The learned question strategy remains available. `Rollback probe search`
removes both. The remaining machine and storage improvements are automatic.

## What runs where

[Native Pi](../examples/native/rt.pi) implements the machine used by chat
and Mind. It has a 512 MiB virtual RAM address space, 1 GiB virtual SSD
and 16 KiB tensor memory. The [TypeScript model](../softwell/README.md)
has different limits. All results below use the native implementation.
Simulated instruction counts and measured wall time have different units.
`Check the chip` reads the native allocator limits. The SSD allocator
tracks 4 KiB pages internally and returns byte offsets. A [boundary
test](../tools/test_chip_capacity.py) writes and reads the last eight
bytes of each device and checks that a one-byte overrun fails.

### Live simulation

A guest is a program executed by Softwell's virtual CPU. The host is
the native Pi program that supplies inputs, runs that CPU and commits
verified results. The two have distinct responsibilities.

| Decision | Softwell guest | Native host |
| --- | --- | --- |
| Practice | [Schedule](../src/pi/swmind.pi) a domain, predict success and choose retries | Assemble tasks, search symbolic programs and independently verify them |
| Learned arithmetic | [Execute](../src/pi/swcognition.pi) supported predictions, counterfactuals and forecasts | Parse questions, select rules and compare independent answers |
| World | [Resolve](../src/pi/swworld.pi) strides, terrain, collisions, lift outcomes, hidden swaps and contact | Keep private state apart from observations and reconstruct scenes |
| Lift experiments | [Apply](../src/pi/swtrial.pi) a change in strength or load and select the test weight and rests for both training and live probes | Preserve the original crate and keep hidden parameters out of the observations |
| Body | [Compute](../src/pi/swbody.pi) poses, sensation, balance, rest needs and changes in physiology | Assemble public frames, preserve earlier observations and reject incomplete moves |
| Delivery | [Check](../src/pi/swcontract.pi) translated continuations, reservations, remaining jobs and credited cargo | Ground names and phrases, handle ambiguity and stage all actions before saving |
| Time | [Check](../src/pi/swclock.pi) that sensors, world and movement history agree and compute cumulative time | Replay the saved evidence and replace the clock and body together |

Try these commands in a disposable profile.

```text
Body episode 4 0 1
Softwell clock trace
Checkpoint Pi
Body visit 6
What time is it in your world?
Rollback Pi
Softwell clock trace
```

One physical transition advances the simulation by one tick. A second
episode starts its own local count and carries the previous elapsed time
forward. Even two identical episodes count separately. Planning, reading,
replaying and running practice do not add physical ticks. The time report
uses `tick` for cumulative physical time, `base` for completed scenes,
`scene_tick` for the current scene and `steps` for the instructions retired
during that clock check. A HALT fetch does not retire an instruction.
The workers record `observed_tick` at wake. Their own `mind_sw_steps`
counts scheduling work. Neither is a wall-clock measurement.

The optional `clock BASE LOCAL` record precedes the current pose in
`body.state`. The same checksum covers both. Replay checks the stored
local tick against the reconstructed scene. An older profile has no
record of elapsed time across discarded scenes. It starts with the time
visible in its current scene. The checksum detects corruption and cannot
authenticate a writer who replaces the whole record. The launcher brings
standalone body and learned policy files into its first profile. A present
but empty Softwell image stops recovery to protect the saved state.
When replay fails, both managed workers stop before saving practice or a
new image. A genuinely absent scene starts at zero. A valid checkpoint
can still restore the profile.

[Register programs](../src/pi/swguest.pi) run with at most 64 words and
64 fetches per invocation. The prediction compiler permits at most 13
inputs and literals combined and a depth of 16. Unsupported expressions
retain native evaluation. Once an expression is dispatched, a fault,
timeout or disagreement with its independent check withholds the answer.
A failed guest invocation returns no partial register window. The clock,
movement and checkpoint [tests](../tools/test_sw_lifetime.py) cover
interrupted saves, corrections and restart.

### Reusing fixed guest programs

The native loader keeps up to 16 verified register programs in 8,576
bytes outside the temporary Pi heap. The body, motor and lift experiments
pass pure zero-argument assemblers with no captured variables. The key
is the assembler's code address within this process. Only the instruction
words, key, length and divisor mask survive between calls. Generated
programs and any additional builders use temporary storage.

The virtual CPU still executes each instruction. Every call starts with
fresh registers and checks its inputs, divisors, entry point, output
window and budget. The [loader tests](../tools/test_guest_execution.py)
exercise cache hits after memory release, invalid code, rejected inputs,
budget exhaustion and more assemblers than fit in the store.

To time a change, compile `examples/native/bodyworldcheck.pi` in both
checkouts and run `python3 tools/bench_sw_body.py BASELINE CANDIDATE`
with the two executable paths. The benchmark alternates run order and
requires identical output for all 1,728 combinations of station, load
and strength. The timing includes process startup and output.

### Vocabulary exchange

A completed managed host or image publishes a vocabulary snapshot
bound to the saved state and its word definitions and activity flags.
A stale or inconsistent snapshot supplies no peer candidates. If the
host has no snapshot, its validated vocabulary can still supply dormant
candidates. Any existing checkpoint must be complete and agree with it.
A malformed word invalidates the proposed vocabulary
because renumbering the rest could redirect a previously saved call.

The image snapshot also binds saved practice programs to the same
checkpoint. Chat and self-check replay them against current tasks with
the image's own word numbers. A task solved by both workers counts once.
A restored or invalidated image changes that answer without changing
Mind's win counts. The exchange accepts up to 128 words. Larger host
vocabularies can still be used locally across restarts.

An image keeps a logical word table and a separate package registry.
A logical slot without a certified package has no registry index.
The driver checks every mapped slot on reload. Imports and their
uncertified dependents cannot acquire a package certificate by crossing
from the host. Managed Heed lessons can enter either worker first.
See the [exchange test](../tools/test_word_exchange.py).

### Checkpoint size and recovery

The runtime tracks zero, dirty and previously checked nonzero pages outside
the guest address space. On save it inspects dirty pages for changes to
zero. A compact file contains the full set of nonzero pages, so it can
stand alone. On load, the runtime verifies the digest, lengths, page order,
page bounds and filesystem header before expanding a compact image.
Reloading clears old pages, including holes, and invalidates the read window.

`SWPG0001` is an eight-byte tag followed by the logical byte length and
page count, then sorted pairs of page number and 4,096 data bytes. All
integers are little-endian unsigned 64-bit words. The last 32 bytes are
the SHA-256 of all preceding bytes. The public save and load counts still
refer to logical bytes. Use the host file size to measure physical output.
The loader accepts legacy flat images. Unmounted tensor images, unaligned
images and snapshots over 4,096 nonzero pages retain the flat format.

[Profile generations](../tools/profile_checkpoint.py) store changed pages
in a single immutable pack and reuse unchanged pages by content hash.
References point directly to their owner. The writer consolidates when
the previous image spans 32 packs. Restore checks referenced pages and
the complete image signature before replacing live files. Keep the whole
checkpoint directory together. Older generations can own pages needed
by newer ones. Version 1 profiles remain readable. Older binaries lack
support for the new compact image and version 2 archive formats.

In the one-day `mindsvc` test, 10 nonzero pages occupied 41,096 bytes
including metadata, down from 538,279,936 flat bytes. A one-page change
added one 4,096-byte pack plus the generation manifest. Local median
unchanged commits in isolated profiles containing just the active marker
and image took 1,558 ms with the previous flat image (three trials) and
0.57 ms with the compact image (15 trials). These results describe a very
sparse fixture. Dense model storage can behave quite differently.

### Virtual CPU

The executor dispatches scalar instructions by opcode group, checks
ordinary data words against cached partition bounds and combines a
comparison with a matching conditional branch when both fit the remaining
instruction budget. Guest accounting still charges both instructions.
[The regression program](../examples/native/swcpucheck.pi) covers
preemption, resume, invalid operands, memory boundaries and arithmetic.
Its `bench` mode runs 24 scans through Mind's actual index lookup code
with 32,768 empty slots. The before and after binaries retired 7,963,176
guest instructions each. Median local elapsed time over nine runs per
binary fell from 325 ms to 112 ms.

### Learning and choosing an execution plan

[The original planner](../src/pi/probeplans.pi) remains the independent
reference. During synthesis, Pi reuses partitions and answers to common
subproblems across 168 question strategies. The cache key includes the
exercise, surviving rows and expression prefix. Entries include the
equivalent uncached work so previous evidence replays byte for byte.
Pi independently scores the winning tree before saving it.

[The measurement kernel](../src/pi/swprobe.pi) groups hypotheses that
predict the same reading. The reference kernel tests every ordered pair.
The symmetric kernel compares each unordered pair once and updates both
rows. Each worker or active chat owns a 285,952-byte workspace plus a
16-byte header. The cache holds at most 192 compiled programs, covering
12 row counts, eight column counts and two kernels. Only the shape enters
the code. A launch clears its data, registers, partition and result area
even when it runs out of instructions. Restoring a checkpoint or changing
the strategy rebuilds the session.

[The tuner](../src/pi/probeopt.pi) first verifies both kernels against
independent native partitions and tries memoization, early stopping and
their combination. It chooses on 16 practice cases and checks eight
separate cases. This produces the version 1 execution plan.

Next Pi builds a program for each combination of instructions at each
search depth. It can omit a measurement that is already known, resolve a
unanimous or terminal child directly, combine those operations, or leave
the search unchanged. With three levels it generates 64 schedules.
Pi benchmarks these programs on 16 further practice problems using
column checks and forecast calls. It freezes one winner before generating
eight more validation problems. To replace version 1, the winner must
match every reference decision, increase neither counter on any case,
and reduce both totals on each set. Otherwise Pi keeps version 1.
These operations define a bounded search space. Pi does not edit its
runtime source or use host timing to promote a program.

The selected schedule `[3,3,2]` combines both operations at the two lower
levels and resolves simple children directly at the top. On the eight
validation tasks it reduced column checks from 395 to 274 and forecast
calls from 490 to 212. Use `Optimize Softwell` to upgrade a verified
version 1 record. Read-only use continues to accept both versions.
New processes replay the matching search before trusting a saved record.

Chat compares every optimized investigation to the original planner.
Workers compare the first problem and every 64 problems thereafter.
If the kernel fails, a checked tree differs or a checked work counter
regresses, that session falls back to the original planner. This leaves
the saved evidence untouched. `Rollback Softwell optimization` explicitly
removes the execution record while retaining the question strategy.

### Parallel replay

[The batch runner](../tools/softwell_batch.py) runs independent native
processes in private temporary profiles. The host validates every output
tree by replaying its reachable paths. It publishes a batch in request
order only after all workers succeed. A conversation stays sequential.

With `--serve`, [persistent workers](../tools/softwell_pool.py) verify
the records once, then reuse the session for later batches. The native
process still checks both records on each problem. Changed evidence,
malformed responses, timeouts and failed batches discard the pool and
its timing history. Closing standard input stops the workers.

[The scheduler](../tools/softwell_schedule.py) starts with one or two
workers based on estimated work. In persistent mode it learns throughput
for similar batch sizes and costs, separates startup from warm timing,
and tries additional workers when their estimated savings can repay
startup. It prefers fewer workers within 5% of the best time and
periodically retries alternatives. Worker count is capped by available
CPUs, `--workers`, four processes and at least 96 problems per worker
when running in parallel.

### Checks and measurements

On the [288 published problems](../ARCHITECTURE_PROGRESS.md#frozen-transfer-trials)
all trees matched. The original planner used 42,977 column checks,
version 1 used 13,701 and the generated schedule used 10,997.
The symmetric kernel still retires 248,306 instructions versus 541,612
for the ordered-pair kernel. These are separate measures of work.
[Another 120 cases](../tools/test_softwell_transfer.py) cover every table
shape, ambiguous rows, repeated measurements, distances and periodic
signals. All matched both the reference trees and exact optimal scores.
These are now regression cases in the same problem format.

Local Linux median batch times on a shared host, in milliseconds, were

| Cases | Previous one-shot | New one-shot | New warm pool |
| --- | ---: | ---: | ---: |
| First published problem | 297 | 147 | 1.22 |
| 288 published problems | 419 | 198 | 64 |
| 4,096 stress problems | 2,669 | 2,024 | 2,010 |

The comparison interleaved the previous build (`02919ee`) with the new
build and checked every tree. The first two rows used five runs with
one worker. The stress row used three runs with a limit of two workers.
The warm pool tried two, one and two workers in that order. All three
paths include I/O and validation. Only one-shot timings include fresh
processes and policy replay. Training and pool initialization were
measured separately. The host was also running tests, so small timing
differences are inconclusive. The stress batch used 1,741,842 column
checks, down from 2,236,672.

## Reproduce on Linux

Run the full suite with `bash test.sh` or `test.cmd` on Windows. For a
focused comparison on Linux, use Python 3.10 or newer and run

```sh
./build.sh
out/pic examples/native/chat.pi out/chat
out/pic examples/native/probecheck.pi out/probecheck
out/pic examples/native/swcpucheck.pi out/swcpucheck
out/pic examples/native/swprobecheck.pi out/swprobecheck
time out/swcpucheck bench
python3 tools/test_swprobe.py out/swprobecheck --timing
python3 tools/softwell_batch.py out/chat out/probecheck --frozen >out/frozen.jsonl
python3 tools/softwell_batch.py out/chat out/probecheck --stress --workers 1 >out/one.jsonl
python3 tools/softwell_batch.py out/chat out/probecheck --stress --workers 2 >out/two.jsonl
cmp out/one.jsonl out/two.jsonl
```

The timing test interleaves ten passes each of reference planning, native
masks, standalone Softwell, pooled Softwell and the generated schedule. It excludes training, input parsing and
file access. For your own batch, omit `--frozen` and `--stress` and supply up
to 4,096 [investigation objects](chat.md#choosing-what-to-measure), one
JSON object per line on standard input.

For a persistent session run the following command and send one JSON array
per line. The example repeats a problem to show worker reuse. The program
writes one array of plans to standard output and a timing report to
standard error for each completed batch.

```sh
python3 tools/softwell_batch.py out/chat out/probecheck --serve <<'BATCHES'
[{"rows":[[5],[9]],"targets":[8,12],"budget":1}]
[{"rows":[[5],[9]],"targets":[8,12],"budget":1}]
BATCHES
```

Use matching builds of the native programs and Python tools. To limit
concurrency add `--workers 2`. The first report includes training time.
Check `started` and `reused` for process counts and `batch_ms` for the
elapsed time of that batch.
