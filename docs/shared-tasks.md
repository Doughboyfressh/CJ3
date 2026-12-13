# From experience to action

A walk can teach Pi a calculation. A calculation can determine how much work
Pi schedules after finding a crate. Both directions use the same managed
profile. Start `./pi` or `pi.cmd` in a fresh checkout for the examples below.
The first example teaches a numeric rule. The second combines a search,
a calculation and a delivery instruction.

## Learn the cost of walking

Start a simulated episode. The last number in each visit is a destination.

```text
Body episode 4 0 1
Body visit 6
Body visit 3
Body visit 7
Body visit 1
Body visit 8
Body visit 2
Body record energy
walk from 2 to 9?
Why?
```

Pi records six measured costs. It has never made the trip from 2 to 9 in
this episode. Asking about it triggers ordinary program discovery. The
result is **14**. The fitted rule doubles the distance between stations.

Close Pi and reopen it. The following two commands start from the same place
because the first one leaves the record unchanged.

```text
walk from 9 to 2?
Body visit 9 within 13
Body visit 9 within 14
Why?
Body stations trace
```

The second budget permits the trip. Pi also checks the actual energy spent
before committing the visit. A low estimate cannot authorize a trip over
budget. The budget counts steps only. Rest, lifting, heat and elapsed time
remain in the physical record.

[Energy readings](../src/pi/walkenergy.pi) come from the energy drops on
walked steps in replayed direct visits. `Body record energy` is explicit.
Search stops, following a phrase, predictions and imagined trips do not
supply examples. Each pair is stored lower station first. On initial adoption,
every pre-existing example of that pattern must agree with a measured pair.
Conflicts stop the batch. Repeated recordings skip duplicate pairs.

After an export, exact questions and simple `Imagine` queries about these
pairs accept either order. Explicit model interventions such as
`| set @a = 8` still address the underlying ordered inputs. The learned
program is conditional on these observations. A different simulation
could have different costs.

## One instruction, two possible outcomes

The bundled packing instrument lets Pi discover a rule for the question
below. The packing question starts a separate numerical lesson. The
simulator supplies the station that will become its first input.

```text
pack 11 crates with 7 extras?
Teach language seek() => busca luna
Teach language entrega => continue
Body episode 2 0 1
Body call luna
Body visit 6
Body find luna
Body verb busca luna
Body episode 12 0 1
Where is luna?
Checkpoint Pi
```

The checkpoint includes the vocabulary, the calculation, the body and the
world. Use a fresh profile for this example because `Checkpoint Pi` sets
the active rollback point. Move two crates out of view.

```text
Body swap 2 6
Where is luna?
Body plan seek() | route 6 2 for pack @station crates with 1 extras | entrega
Body act seek() | route 6 2 for pack @station crates with 1 extras | entrega
Why?
Body route trace
```

Return to the checkpoint and move a third crate before asking again.

```text
Rollback Pi
Body swap 2 6
Body swap 6 1
Where is luna?
Body plan seek() | route 6 2 for pack @station crates with 1 extras | entrega
Body act seek() | route 6 2 for pack @station crates with 1 extras | entrega
Why?
Body route trace
```

The memory question still reports station 2 in both cases. Both previews
defer the job count until contact. The following differences first emerge
during the search.

| Observed result | Two crates moved | Three crates moved |
| --- | --- | --- |
| Stops | 2 → 6 | 2 → 6 → 5 → 4 → 3 → 1 |
| Station where Pi felt mark 3 | 6 | 1 |
| Verified calculation | (6 + 1) × 1 | (1 + 1) × 1 |
| Jobs scheduled | 7 | 2 |
| Jobs performed | 2 | 2 |
| Jobs remaining | 5 | 0 |

`seek()` is a taught phrase. The [language resolver](../src/pi/tasklanguage.pi)
does not execute source code. It can translate a phrase once to a demonstrated
walk, a demonstrated search or up to twelve repetitions of `continue`.
It refuses competing interpretations, chains of translations and arbitrary
commands. Bare learned phrases and `Where is NAME?` only recall knowledge.
Use `What did you learn?` to review the simulation alongside earlier reports.

## Task rules

- `Body plan` checks meanings and known constraints. A future contact can
  still change what is feasible. Planning records an answer for `Why?` without
  changing the world or adding training evidence.
- `Body act` accepts one to eight clauses separated by `|`. A route clause
  has the form `route LOAD PRICE for QUESTION`. LOAD is a request of 2 to 6
  units. PRICE is the cost of a strength test, from 0 to 99.
- QUESTION must match an already verified two-input program. Use
  `@station` for current contact and `@visits` for the number of visits so
  far in the episode. The result must be 1 to 12 jobs. The route performs
  its first job immediately. Later clauses can advance the route.
- A rejected instruction discards the staged actions. A completed search
  that runs out of visits is a different outcome. Pi retains those real
  observations, reports the incomplete search and skips all later clauses.
- The episode limits are 12 visits and 48 reserved jobs. The existing body
  journal replays the realized physical actions and outcomes. A later
  correction to a rule changes future instructions without rewriting past
  actions. Use `Checkpoint Pi` and `Rollback Pi` for the full profile.

## What is shared

| Component | Responsibility |
| --- | --- |
| [Task execution](../src/pi/tasks.pi) | Resolve meanings, bind observations to inputs and stage a single update. |
| [Cognition](../src/pi/cognition.pi) and [Mind](../src/pi/mindcore.pi) | Recheck observations and program dependencies. A supported discovery can enter overnight replay. A saved episode alone does not promote a word. |
| [Softwell](../src/pi/swguest.pi) | Isolate six private clients. Movement, measurement, travel, search and delivery use a register loader. Probes retain a separate working memory area. |
| [Body memory](../src/pi/bodymemory.pi) | Reconstruct the scene, contacts and walks before replacing the current record. |
| [Profile checkpoints](../tools/profile_checkpoint.py) | Recover the corresponding generation of files together, including lessons and saved machine state. |

Run `python3 tools/check_integration.py` to trace native imports and check
the shared Softwell entry points. Add `--json` for the importing paths and
executable targets of each core module. This measures source reachability.
The [task tests](../tools/test_shared_tasks.py) compare native movements,
observations and saved state with the corresponding individual commands.
The full platform suites also check the compiler, language, probes, body
and checkpoint recovery.

## Host programs and Softwell guests

The native directory also holds sources for the virtual CPU. `List programs`
shows host jobs that declare `skill main()`. `List guests` shows programs
marked with `# target softwell` on the first line. A guest expects a VM
driver to prepare its memory. Chat declines to launch it as a host process.
A library shim such as `wordlib.pi` belongs in imports only.

To compile a guest from the repository root on Linux, run the following.

```sh
sh build.sh examples/native/swops.pi out/swops.sw softwell
```

Standalone workers, test drivers, the reference implementation and archived
research keep their own entry points. The audit does not treat research
artifacts as chat code. Nothing runs continuously while Pi is closed.
