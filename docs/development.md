# Pi developer guide

Run the commands in this guide from the repository root. To start a conversation, see the [chat guide](chat.md#start-pi).

## Phase 1 decision rules

For a given question and the same observations, changing the entry point
must preserve the answer or the reason to withhold it. A caller can supply
a different journal to run an isolated trial. A trial cannot borrow the
open conversation's lessons or use evaluation labels for practice.

| Decision | Shared implementation | What can proceed |
| --- | --- | --- |
| Publish a measurement or discovery | [observations.pi](../src/pi/observations.pi) | Both the observation journal and the saved learning state still match the evidence used by the writer |
| Recall a research answer | [researchmemory.pi](../src/pi/researchmemory.pi) | The notebook and available bench readings agree, regardless of row order |
| Resolve a saved rule | [reasoning.pi](../src/pi/reasoning.pi) | A rule that still passes its observations, dependencies and independent Mind check |
| Answer a concrete question | [worldtrace.pi](../src/pi/worldtrace.pi) | Every required intermediate call works on its actual arguments and the competing answers agree there |
| Choose a measurement | [simulation.pi](../src/pi/simulation.pi) | A fresh search or saved comparison with the same pairing of programs and source calls |
| Reuse a lesson | [mindmemory.pi](../src/pi/mindmemory.pi) | One supported meaning across inputs, with aliases, dependencies and vocabulary addresses checked again on restore |
| Read a previous prediction | [predictions.pi](../src/pi/predictions.pi) | The historical answer stays distinct from what the latest evidence supports |
| Explain or save a result | [chatlessons.pi](../src/pi/chatlessons.pi) | A saved query still returns the same result and supporting evidence without repeating a command |
| Plan or perform a walk | [walkdecision.pi](../src/pi/walkdecision.pi) | The route uses the current terrain and direction. The body commits only after replaying its recorded observations |
| Retain a new policy | [judge.pi](../src/pi/judge.pi) | Both policies were measured on the same suite and the candidate retains every earlier practice and validation success |

For example, two programs may agree for seven crates and four extras but
disagree for other quantities. Pi can answer the first question. Neither
program can teach a worker a unique rule until another observation resolves
the ambiguity. If an intermediate call is disputed, simplifying the final
expression cannot rescue that answer.

Use `observation_snapshot()` before evaluating a proposal from the
active profile. It reads the journal on either side of the saved state
and retains the raw bytes of both. Missing and empty files are distinct.
An unreadable file stops the decision. Use `observation_commit` for
a batch of measurements and `cog_save` for a proposed state. Each
rechecks both files with the profile's `pi_observations.lock` held,
then verifies the bytes it wrote. Leave the lock file in place after
closing the handle. On contention or changed evidence, start over with
a fresh snapshot. Multi-file recovery still uses checkpoints.

For a whole-file replacement, `profile_replace` creates the staging
file exclusively, checks the bytes and renames it into place. The body
and legacy learners also supply the previous bytes. A staging collision
must leave the other writer's file intact. Custom worker destinations
pass through `explicit_memory_path_ok`. Keep experiment files outside
managed profiles and checkpoint directories.

Pass the captured journal and discovery state to
`cog_library` for point queries or `evidence_reusable` for general reuse.
Use `world_decision` for an explanation or `world_value` for the number.
A proposed answer passes the same checks before publication. For a new
trial, bind its own initial words, episodes and policy. The evaluator
checks the Pi expression against Mind and checks the compiled Softwell
program when one exists. A supported guest that faults cannot fall back
to the native answer.

When adding a read-only question to chat, put the resolved arguments
in `chat_read_turn` so an explanation can check the same query later.
Keep commands that teach, measure or start workers outside that function.
For a numeric comparison, check the requested inputs as well as the
proposed measurement. A resumed question must still be the question Pi
would ask now, even if its old forecasts are missing.

Practice checks which words the current attempt can use. A dormant word
may implement part of an enabled word without becoming available as an
independent choice. A cache hit that claims transfer from a prior task
must reproduce the same proposal and effort from the recorded sources.

## Verify a change

Run `python3 tools/check_integration.py` from the repository root. The
audit starts at each native, guest, compiler and standalone Softwell
entry point. It also follows the two Pi research drivers, using the same
Mind import shim as the word reuse experiment.

Add `--json` to inspect individual paths. The `call_edges` table lists
possible calls per executable. The `indirect_calls` table groups the
targets by caller and variable. For example, `instrument_call.read` can
reach a table reader or the simulated bench in chat. A name like
`prepare_eval@1` identifies the first closure created in that skill.
`observation_access` gives the shortest route to each journal operation
through each direct caller. `shared_paths` gives one path for each required
check. A new executable
that calls a shared verifier inherits that verifier's checks, even if its
name is absent from the list of deployed readers. The audit checks which source
file owns each protected function and who can call it, directly or through
a stored function. A local copy with the same name fails this check. A valid path in
one branch cannot excuse another caller that skips admission.
The compiler's [direct call rules](../LANGUAGE.md#restricting-calls)
must agree with the audit's allowed callers. Removing or widening a
declaration in a source file also fails the audit.

The audit follows named values, parameters, captures, returned callbacks
and the closures the compiler creates for comprehensions. It tracks
reordered and sliced lists, keeps explicit nested selections, and bounds
expansion through repeated selectors. It joins repeated assignments and
branches, and allows all fields for a computed index. An empty target
list needs an explicit explanation. For example, a register loader may
receive assembled words. Chat, ask, self and both practice workers check
competing rates against the same evidence. When a new reading changes a
saved comparison, each reader rechecks it in memory. Practice, cognition
status and the lists of learned operations and quantities share the same
check for a reusable program. A question with concrete inputs can still
have an answer where competing programs agree. The audit
also checks for paths from a prediction query, saved-world report,
simulation or plan preview to a journal writer or body update.
The graph shows possible calls. Run `python3 tools/test_pi_calls.py` to
compare the analysis with a compiled callback and check cases where a
stored function must remain unused.

To check actual decisions on Linux, build `chat`, `ask` and `self` from
`examples/native` and run
`python3 tools/test_decision_consistency.py out/chat out/ask out/self`.
The [test](../tools/test_decision_consistency.py) restores a checkpoint
and rotates which question Pi answers first. It compares live responses,
nested calls, saved predictions and physical actions. One check replaces
six tiles in two cartons with nine in three. The fitted rate is still
three, so nine cartons at four marks per tile still gives 108 marks.
Pi must ask for a fresh calculation before saving that answer. Replacing
an unrelated bolt count in the same file must leave the answer usable.
Both platform suites run this test.

With a bootstrap compiler, run
`python3 tools/test_reasoning.py seed/pic` to exercise the decision rules
directly, through a stored function, and through practice. The test
substitutes a different Mind expression, a mismatched guest, a missing
dependency, and conflicting evidence. It also checks that a failed
prediction cannot leave a successful discovery on disk. It exercises
lock contention, linked files and changes to each journal between
evaluation and publication. Run `python3 tools/test_reach.py seed/pic`
for the compiler checks and `python3 tools/test_transfer_studies.py seed/pic`
for the independent reuse experiments.

See [shared tasks](shared-tasks.md) for a full cross-domain example and
[build targets](shared-tasks.md#host-programs-and-softwell-guests) for how
Pi distinguishes native jobs from Softwell guest programs.

From the repository root, build Heed and give it two lessons using a fresh lesson file. The sum alone leaves several explanations for “ravels.” The product distinguishes doubling each element from doubling the final result.

**Linux x64**

```sh
./build.sh examples/native/heed.pi
out/heed memory out/lessons.txt teach "sum of ravels" 2,3 10
out/heed memory out/lessons.txt teach "product of ravels" 2,3 24
out/heed memory out/lessons.txt use "product of ravels" 3,5,7
```

**Windows x64 (Command Prompt)**

```bat
build.cmd examples\native\heed.pi
out\heed.exe memory out\lessons.txt teach "sum of ravels" 2,3 10
out\heed.exe memory out\lessons.txt teach "product of ravels" 2,3 24
out\heed.exe memory out\lessons.txt use "product of ravels" 3,5,7
```

The last command prints **840**. Heed applies the learned rule to the new inputs and multiplies 6 × 10 × 14. Each command starts a fresh process and reads the same lesson file.

Run `./test.sh` on Linux or `test.cmd` on Windows for the compiler self-build and golden-output checks. Both runners use [a fresh working directory](../tools/run_golden.py) for each
golden program. This keeps a personal profile and earlier trial files out of
the run. When adding a program that reads fixtures, declare its inputs in
`stage_inputs`. The runner compares the output outside that directory.
Only the self-model receives the historical Mind transcript it analyzes.

The build scripts also accept other Pi source files. The compiler supports cross-compilation with `pic SOURCE OUTPUT linux` and `pic SOURCE OUTPUT windows`.

## Refresh the bootstrap compilers

After a change to `examples/pic.pi` or `examples/native/rt.pi`, the suite may report a stale seed. Normal builds leave both seeds alone. To refresh them, run `./build.sh reseed` on Linux or `build.cmd reseed` on Windows.

Reseeding runs the full suite, checks that the compiler builds itself byte for byte, and cross-compiles the other platform's compiler. Both copies are verified before installation. Run the suite again and check for `seed is current` and a match for the other platform. Commit both binaries together and keep `seed/pic` executable in Git.

## Teach Heed a word

The [quick start](#quick-start) teaches “ravels” and applies it to a new list. The following examples explore how Heed handles ambiguous lessons and learns more complex rules.

The lesson file stores observations. Repeating the same word, operation, and input with a new
answer corrects that observation. The same file is a Mind lesson: a word with one meaning becomes a building block the search can use, and Softwell runs a program made from it. The learner tries small shifts and scales first. If all of
them fail, it tries a bounded search for a scalar expression and checks it against every saved
example for the word. Supported operations are sum, product, count, largest, and smallest on
nonempty lists of integers.

Run `out/heed review out/lessons.txt` to use that memory in the ordinary Heed curriculum.
When practice examples support multiple readings, Heed can save them and ask for a distinguishing
example. Answer with `teach` and rerun `review` to see how the correction transfers.

When a `use` request has several possible answers, Heed tries questions on other small
lists. It chooses a question that minimizes how many different answers to your original
request could remain after the reply. Teach the reply and repeat the original request.
Different meanings can agree on that request and still disagree on a later one.

For example, teach that the product of “vems” on `0` is `0`, then ask for the product
on `4,5,6`. Heed asks for the product on `3,5,7`. If you teach `-105`, it can answer
`-120` on the original list while it still needs another observation for `7,8`.

Run `./build.sh examples/native/inquiry.pi` and `out/inquiry compare` to compare
the two question policies. It prints the number of ambiguous requests, the number
of request/rule pairs, and how many each policy resolves with one reply.

## Layout — one structure

Pi is one structure: a core, organs around it, worlds it lives in, and tools.
Nothing else is core.

| Path | What |
|---|---|
| `src/pi/` | **the core** — shared modules: `mindcore.pi` (Mind: episodes, word library, genome, day/night loop), Heed learner, Tongue library, `interp.pi` verifier, chat and domain modules |
| `examples/pic.pi` | compiler organ (compiles itself); `seed/` holds bootstrap fixpoints |
| `examples/native/` | **the catalog** — every runnable program and native library; `rt.pi` is the runtime organ, one-line shims re-export `src/pi/` modules by bare name, `list programs` in chat enumerates mains. Worlds live here too: chip, data, population, primitive invention, instruments |
| `examples/native/golden/` | golden programs and memory checks (`test.sh`/`test.cmd`) |
| `examples/native/benches/`, `measurements/`, `data/` | instrument and dataset files beside their worlds |
| `softwell/` | Pi's machine: virtual vCPU, vGPU, vNPU, vRAM and vSSD on the modeled chip (512 MiB RAM, 1 GiB SSD, 16 KiB TMEM, 32-byte bus, 256 SMs), one shared clock. No physical chip |
| `tools/` | Python tools: repair/memory (live), refinement checks, world generators and scorers (locked-law side, never Pi-visible) |
| `research/eating/` | Eating language models — the prototypes, reports, and verify data for every round (warm, cold 1–7, word-reuse, cold interventions); files over 50 MB are excluded and reproducible from the scripts |
| `seed/pic.exe`, `seed/pic` | the [bootstrap compilers](#refresh-the-bootstrap-compilers) for Windows and Linux |
| `build.cmd`, `test.cmd` | build and test on Windows |
| `build.sh`, `test.sh` | build and test on Linux |
| `LANGUAGE.md` | the full language — syntax, words, modules, and how it runs |
| `BRAIN.md` | the brain's design — the learning principles behind Pi's core loop |

The older `.pi` files directly in `examples/` predate the self-hosted compiler and don't all build yet; the
working code lives in `src/pi/` and `examples/native/`. See `LANGUAGE.md` for the details.

## Local data

The build scripts write generated binaries to `out/`. Local experiments also keep lesson logs, indexes, reference text, and model snapshots in the profile (`.pi-profile/` with the launcher) or `out/` for standalone runs. The bundled bootstrap compilers live in `seed/`; the Heed quick start creates its own lesson log.

## Status

A personal research project. Windows x64 and Linux x64.

On Linux the language, the runtime, files, folders, child processes (`spawn`, `par for`), sockets and the clock
all work, and the whole test suite passes against the same golden files as Windows. Softwell is the machine on
both hosts. There is no NVIDIA driver to load. What is still Windows-only: `http()` (WinHTTP), and the screen,
mouse, keyboard and sound words. A program that reaches for one of those on Linux stops with a message naming it.
