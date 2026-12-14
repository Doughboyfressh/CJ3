# Pi

Pi is an experimental AI that learns small programs from examples.
It checks the rules it discovers against observations and reuses them
in conversation, planning, and simulation.

Pi runs locally. It has [its own language](LANGUAGE.md), a
[compiler that builds itself](examples/pic.pi), and a virtual machine called
[Softwell](softwell/README.md). [Mind](src/pi/mindcore.pi) evaluates the
programs Pi learns.

Pi's [five phases](docs/research.md#five-phases-of-embodied-learning) connect
reasoning and memory with autonomous experiments, planning and transfer.
You can [trace a prediction](docs/shared-tasks.md#follow-one-calculation) and
see how new evidence changes it.

In its [simulated world](docs/embodiment.md), Pi can find
a simulated crate, learn its lifting limit and test for changes while
moving cargo. It can also [learn words by walking](docs/embodiment.md#learn-words-by-walking)
and [find a named crate after it moves](docs/embodiment.md#find-a-crate-after-it-moves).
Past searches help it [decide when to trust a clue](docs/embodiment.md#learn-when-to-trust-a-clue).
It can [measure uphill and downhill costs](docs/shared-tasks.md#find-nova-on-a-ridge)
and [use a calculation to schedule deliveries](docs/shared-tasks.md#one-instruction-two-possible-outcomes).
Ask `Softwell clock` to check [simulation time](docs/softwell.md#live-simulation)
across episodes and restarts.

## Run Pi

Install Python 3 and run the launcher from the repository root.

| Platform | Command |
| --- | --- |
| Linux x64 | `./pi` |
| Windows x64 (PowerShell) | `.\pi.cmd` |

The first launch builds the native chat program. Pi saves lessons in `.pi-profile/`.

## Try it

On first launch, try these three prompts.

```text
pack 11 crates with 7 extras?
Why?
Imagine: pack 9 crates with 6 extras
```

Pi samples the [packing table](examples/native/measurements/packing.pair)
and learns the rule `(crates + extras) × extras`. It predicts **126** for
the first question and **90** for the hypothetical case. Neither input
pair appears in the table.

## Explore

- [Chat guide](docs/chat.md) · Teach a rule, correct a prediction, or simulate a change.
- [Developer guide](docs/development.md) · Build Pi programs and run the tests.
- [Eight-stage architecture](ARCHITECTURE_PROGRESS.md#eight-stage-goal-and-current-evidence) · See what works and what remains open.
- [Research notes](docs/research.md) · Read the experiments, measurements, and roadmap.
