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
reference for decisions. During synthesis Pi builds partitions once per
practice problem and reuses them across the 168 strategy programs. It
rechecks the winning strategy with the original evaluator. A session caches
verified evidence only while both source files still match byte for byte.
New processes and restored checkpoints verify the evidence again.

[The compiler for measurement masks](../src/pi/swprobe.pi) emits a bounded
vCPU program for each table shape. Each bit records whether two hypotheses
predict the same measurement. One program tests every ordered pair. The
candidate compares each unordered pair once and updates both rows. Both
run in private memory under an instruction limit. Native Pi uses the
resulting masks to plan subsequent questions.

[The tuner](../src/pi/probeopt.pi) checks both programs against independent
native partitions and tries three search variants. One reuses solved
subproblems, one stops evaluating alternatives that cannot win, and one
combines them. Pi measures 16 practice cases, freezes the best choice, then
checks eight separate cases. Promotion requires identical decisions, no
per-case work increases, and lower total instruction and column counts on
both sets. Measurements are deterministic. Wall-clock timings do not decide
promotion. The candidates are supplied transformations. Pi does not edit
its own runtime source.

On the [288 public cases](../ARCHITECTURE_PROGRESS.md#frozen-transfer-trials)
every decision tree matched the original. Column checks fell from 42,977 to
13,701. Comparing the two virtual kernels, retired instructions fell from
541,612 to 248,306. These are separate measures of work. The original
planner required no virtual kernel. The tests check the underlying masks,
all 168 strategy expressions, saved evidence, tampering and rollback.

### Parallel replay

[The batch runner](../tools/softwell_batch.py) uses Python to schedule
independent native processes. Each verifies a private copy of the same
two records. A cost estimate spreads difficult cases across workers.
Results are validated and returned in input order only after every worker
succeeds. A worker cannot update the user's chat profile. The scheduler
defaults to one worker for small jobs and two for larger ones when available.
An explicit limit allows up to four, with at least 96 problems per worker
when using multiple workers. This parallelism covers independent problems.
A single conversation still runs sequentially.

On the generated 4,096-case stress batch, one and two workers made
2,236,672 column checks each and returned identical trees. Local median
elapsed time over three runs per configuration was 4.21 s and 2.61 s.
These times include worker startup, evidence replay and output validation.
The initial training run is timed separately. Timings vary with host load.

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
masks and optimized Softwell masks. It excludes training, input parsing and
file access. For your own batch, omit `--frozen` and `--stress` and supply up
to 4,096 [investigation objects](chat.md#choosing-what-to-measure), one
JSON object per line on standard input.
