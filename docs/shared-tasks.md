# From experience to action

A walk can teach Pi a calculation. A calculation can determine how much work
Pi schedules after finding a crate. Both directions use the same managed
profile. Start `./pi` or `pi.cmd` in a fresh checkout for the examples below.
Each example assumes a fresh profile.

## Let Pi choose the walks

The first two examples use the default world. Start at station 4, give Pi
six visits and inspect what happened.

```text
Body episode 4 0 1
Body study 6
Why?
Body study trace
Body visit 9 within 13
Body visit 9 within 14
```

Pi walks 4 → 3 → 1 → 2 → 3 → 5 → 2. The first five trips cost 2, 4,
2, 2 and 4 units. Before the sixth trip it predicts **6**, a cost it
has never observed. It then measures 6. On the new route from 2 to 9,
Pi declines the 13-unit budget, then spends exactly 14 under the larger
budget. The final trip adds no training example.

The [selector](../src/pi/walkpolicy.pi) gets the current station, prior
readings and competing programs. It prefers a trip that separates their
predictions. Otherwise it tries an unseen predicted cost, changes distance
when all readings match, or visits the nearest unmeasured pair. For example,
five adjacent walks can support a constant cost of 2. One longer trip
disproves it. Pi needs another successful prediction to verify a replacement.

The [study](../src/pi/walkstudy.pi) checks a prediction against a new walk.
It requires a supported program, varied costs and agreement among the
candidate programs on all 66 distinct station pairs. That agreement is
a computation. Only trips taken in the simulation supply observations.
The visits use the ordinary Softwell travel policy, update tracked crate
contacts and consume the episode's 12-visit allowance. Pi cannot use its
own study trips as demonstrations for `Body teach`.

- `Body study N` allows 1 to 8 visits and stops early on verification.
  A later study can continue from the saved measurements.
- `Body study` reports progress. `Body study trace` shows the active
  observation count and the last batch of choices, reasons, predictions
  and measurements. Neither command moves the body.
- `Body curiosity on` allows up to six visits before `Sleep` or `Live a day`.
  This setting defaults off, persists across launches and requires an active
  episode. `Body curiosity` reports it. `Body curiosity off` disables it.
  The global `Curiosity off` switch pauses all automatic experiments.
- The study waits for pending questions, workers and unfinished deliveries.
  It leaves separately taught walking formulas alone. Once the verified rule
  is supported, the next night can explore another topic.
- `Checkpoint Pi` and `Rollback Pi` include the body, examples, program,
  study record, settings and Mind's episodes. The launcher recovers the last
  complete generation if a study is interrupted. Older builds cannot replay
  the new `study` action in a saved episode.

See the [transfer tests](../tools/test_study_transfer.py) for all twelve
starting stations, the [recovery tests](../tools/test_walk_study.py) for
interrupted writes and the [night tests](../tools/test_study_night.py) for
Mind and Softwell replay. Nothing runs while the launcher is closed.

## Choose the visits yourself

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

Close Pi and reopen it. The two budgeted visits start from the same place
because the first budget is too low.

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

After an export or a study, questions and simulations of a flat walk
accept either order. In `Imagine: walk from 9 to 2 | set @a = 8`, the
origin becomes 8 and the destination stays 2. Pi checks both endpoints
before sorting the pair for the measured rule. Setting the origin back
to 9 leaves the prediction unchanged. A separate user calculation with
the same wording keeps its input order. On configured terrain, ask
about each trip directly because uphill and downhill costs can differ.

## Find Nova on a ridge

Name the crate at station 4 and give Pi up to four trips to measure walking
costs with a pack of 1.

```text
Body episode 4 0 1
Body terrain ridge 1
Body call nova
Body study 4
Why?
Body study trace
Where are you?
```

Pi stops after three trips. It measures **3** units downhill from 4 to 3
and **5** uphill on the return. It predicts **13** for 4 → 7, then
measures 13 crossing the summit at station 6.

Close and reopen Pi in the same checkout. Move to station 12 so the
simulator can exchange the crates at 4 and 3 out of sight.

```text
Body visit 12
Body swap 4 3
Where is nova?
Can you find nova?
Why?
What do you remember?
How much energy would it take to walk from station 5 to station 11?
Why?
```

Pi remembers touching Nova at **4**. When asked to search, it feels mark 11
there and remembers touching that crate at 3. Pi checks **3** and recognizes
Nova by mark 6. It has now used six of the episode's twelve visits.

Pi predicts **20** units for 5 → 11 without moving. The route has one uphill
step and five downhill steps. Ask `walk from 11 to 5?` for the reverse
trip. Five uphill steps and one downhill step cost **28**. Pi knows
the [map](embodiment.md#change-the-ground-and-the-load) and learns the rates from
simulated steps. These rates stay with this episode across restarts. A new
terrain or pack needs fresh readings. The [survey](../src/pi/terrainstudy.pi)
leaves the default world's walking examples unchanged.

A direct request such as `Please find Nova` can move Pi. A taught search
verb paired with a known name also works in a request, as does a single
taught alias for that search. Ask `Where is Nova?` for recall alone.
Use `Body plan` to preview a longer instruction and `Body act` to carry
it out. A plan can defer a delivery count until an earlier walk supplies
the missing measurement. Execution checks the cost before starting the jobs.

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

## Choose a path using learned walks

Give Pi a destination, a walking budget and the phrases it may use.
This example starts in a fresh profile. Teach two strides to the right
and one to the left, then ask Pi to choose its own sequence.

```text
Body episode 4 0 1
Body visit 6
Body teach sava nera
Body visit 3
Body teach tala miro
Body visit 6
Body teach sava tala
Teach language hop => sava nera
Body episode 4 0 1
Body study 6
Body episode 4 0 1
Body plan to 8 within 8 using sava tala | hop
Why?
Body act to 8 within 8 using sava tala | hop
Body stations trace
```

Starting at station 4, Pi can move three stations with `sava tala`
or two with `hop`. Taking the longer stride first would leave a gap of
one station. Pi uses `hop` twice, stopping at 6 and then 8. The verified
flat rule predicts four energy units for each walk. The trace shows only
the two walks Pi actually made in this episode.

- `Body plan to N within B using PHRASE | PHRASE` accepts one to eight
  choices. Each phrase must resolve to one learned walk. Pi may repeat
  a choice or leave it unused. The destination must be another station
  from 1 to 12. The budget is 0 to 99 units for walking alone.
- Pi checks paths of up to eight walks within the episode's remaining
  visits. Each leg needs a verified cost in its direction of travel.
  On terrain, every surface along that leg needs a measured rate.
  Pi prefers the lowest predicted total, then fewer visits, then the
  supplied phrase order. `Why?` shows each leg's estimate.
- `Body act` plans again using the current position, lessons and
  measurements. Pi checks actual walking energy across the whole trip
  and replays the visits before saving them together. If the trip
  exceeds the budget, no visits or contacts are saved.

## Task rules

- `Body plan` checks meanings and tracks the stations and visit counts
  still possible after a search. If finding a crate requires the last
  visit, a later walk from `@visits` to 12 would start and end at 12.
  Pi rejects that instruction before searching. Unknown contacts and
  prices can still change what is feasible. Planning records an answer for `Why?` without
  changing the world or adding training evidence.
- `Body act` accepts one to eight clauses separated by `|`. A route clause
  has the form `route LOAD PRICE for QUESTION`. LOAD is a request of 2 to 6
  units. PRICE is the cost of a strength test, from 0 to 99.
- QUESTION can use a verified two-input program or a verified three-input
  composition of saved words. For `walk from A to B` on configured terrain,
  Pi needs measured rates for every surface on the route.
  Use `@station` for current contact and `@visits` for the number of visits
  so far in the episode. The result must be 1 to 12 jobs. The route performs
  its first job immediately. Later clauses can advance the route.
- A rejected instruction discards the staged actions. A completed search
  that runs out of visits is a different outcome. Pi retains those real
  observations, reports the incomplete search and skips all later clauses.
- The episode limits are 12 visits and 48 reserved jobs. The existing body
  journal replays the realized physical actions and outcomes. A later
  correction to a rule changes future instructions without rewriting past
  actions. Use `Checkpoint Pi` and `Rollback Pi` for the full profile.

## Reuse a saved skill

Ask `What skills can you reuse?` in the launcher. Mind and Softwell
can assign different numbers to the same word. Pi checks the source of
each vocabulary, translates references to earlier words, and preserves
the meaning of every existing call. Reopening a completed run makes
new candidates available before practice. An interrupted run keeps its
original schedule until it reaches a completed boundary.

Two slots may describe the same word after Pi translates their references.
Both addresses stay valid for old memories. The three-input transfer
search counts each distinct chain once toward its limit of 256. A genuinely
different prediction can still stop the delivery.

A word can be available without being active. During list practice Pi
offers compatible dormant words in the same bounded search as the
active words. A solution must pass both evaluators on training and
separate validation inputs. Only the words the solution uses, including
dependencies, can wake through that solution. A corrected demonstration
can withdraw support for a word before the next day of practice.

The [delivery test](../tools/test_word_transfer.py) starts with an
increment operation and a guarded arithmetic operation in a disposable
profile. It gives Pi 28 examples of the form
`Example: batch 4 with 2 plus 0 => 6`. For the new question
`Batch 4 with 2 plus 5?` it obtains **5**. Starting at station 4,
`Body plan route 6 2 for batch @station with 2 plus 5 | entrega`
uses that same answer after `Teach language entrega => continue`.
With `Body act`, the first job and the translated continuation deliver
12 units in total. A conflicting example stops the action.

This path uses eight to 128 distinct input triples, with the last quarter
(at least two) reserved for validation. It checks all eligible direct
list-to-number words and pairs with a list transformation first. It
declines if more than 256 candidate chains would need checking. Competing
chains must agree on the requested count. Only a unique chain can become
a shared episode. Pi considers up to 32 patterns. Each reader rebuilds
its own word references from the same journal. No model file or external
service participates in this calculation.

For a three-input word, `Imagine: QUESTION` checks the same word chains
as the live answer and the delivery planner. Append `| set @c = 7` to
change the third input. Pi checks agreement separately at the original
and changed inputs. Neither simulation adds a prediction to history or
teaches a new example.

A worked formula can also fit a different question with two or three
inputs. While that formula fits, chat gives it priority. A saved program
for the same question cannot authorize deliveries or stay in shared
history on that evidence alone. Another example can separate the rules.
`Why?` after a plan or a delivery identifies the recalled composition
and how many examples Pi checked.

## What is shared

In a fresh profile, try a set of examples that support two explanations.

```text
Example: pack 1 crates with 1 extras => 1
Example: pack 4 crates with 2 extras => 2
Example: pack 9 crates with 3 extras => 3
Example: pack 16 crates with 4 extras => 4
Example: pack 25 crates with 5 extras => 5
Example: pack 36 crates with 6 extras => 6
pack 49 crates with 7 extras
Trace prediction: pack 49 crates with 7 extras
pack 8 crates with 2 extras
Example: pack 10 crates with 2 extras => 2
pack 8 crates with 2 extras
```

Dividing crates by extras and copying the extras both give 7 for the
first question. The trace lists the additional arithmetic rule in
`inferred_checks`. At 8 and 2 the answers diverge. Pi asks for an
observation and withholds delivery. The last example rules out division,
so Pi can now answer 2. The [order test](../tools/test_decision_consistency.py)
checks that asking about inventory first cannot settle the disagreement.
The same check applies at each intermediate call in a calculation.
When Pi investigates a table it compares both explanations against the
reading. If the table changes while a question is pending, Pi rechecks
whether it still needs that answer before recording a reply.

If equally supported translations imply different targets or delivery
counts, Pi asks for clarification before acting. An explicit correction
can resolve the ambiguity. Two phrasings that specify the same action
can proceed. [Action tests](../tools/test_action_meanings.py) check
these outcomes and verify that a refusal leaves the body unchanged.

A new lesson can also reopen a previously settled calculation. For example,
two rules may fit the same five measurements yet imply three and ten jobs
at station one. Pi can still act at a station where both agree. At station
one, it withholds the prediction and leaves the body in place until a new
measurement settles the question. Restoring an earlier checkpoint restores
the uncertainty too. See the [delivery test](../tools/test_sw_cognition.py).

Walking estimates, budgeted visits and deliveries use a [shared decision
trace](../src/pi/worldtrace.pi). When two rules predict 12 and 13 energy
units for a walk, a budget of 12 does not authorize it. A measurement
on a different walk can resolve the disagreement. The
[walking test](../tools/test_situated.py) checks chat and the self-check
before and after that measurement.

A saved rule that scales one other operation is checked against every
eligible source in the 32-entry graph. A [delivery test](../tools/test_sw_cognition.py)
places the only dissenting prediction seventeenth, beyond the 16 results
kept during ordinary discovery. The body stays put on the disputed input
and can still plan where all sources agree.

For saved combinations and thresholds, Pi repeats the bounded search
over independent sources. A later lesson can replace one term of a sum
or supply a different threshold that fits every earlier example. A
disagreement blocks the affected delivery and withdraws the rule from
both workers until another measurement distinguishes the alternatives.
An incomplete search also withholds the result. The [practice tests](../tools/test_mind_memory.py)
show how fresh evidence can confirm the original rule or select its rival.

### Follow one calculation

After teaching the [invoice example](../tools/sequence_lessons.py), try
`Trace prediction: invoice 5 beams with 4 struts`. The JSON response includes
the following calls in execution order.

| Operation | Inputs | Result |
| --- | --- | ---: |
| Weigh the beams and struts | 5, 4 | 126 |
| Rate the weight with the struts | 126, 4 | 16,907 |
| Invoice the beams and struts | 5, 4 | 16,907 |

The second operation receives the weight produced by the first. The
`steps` list keeps each call even when an operation runs twice. The
`sources` map also includes any original lesson that supplied a borrowed
distinction or repeating coordinate. Each entry identifies its method,
example count, and separate SHA-256 digests of its program and evidence.
An instrument reading contributes its table version after replay. A
digest identifies the inputs to a comparison and cannot validate a
program by itself.

This question reads verified two-input discoveries and three-input word
compositions. Word traces identify the definitions of the words and
their dependencies, so moving a word to another slot preserves its
identity. Live readers can recheck competing rates without saving a
discovery or changing the original prediction. Pi withholds
the trace if a required example, source or intermediate value fails a
check. It leaves discovery, experiments, physical actions and the most
recent explanation untouched. [Cross-reader tests](../tools/test_predictions.py)
exercise chat, nested and standalone questions and the self-check.

#### Revisit an earlier prediction

In a managed profile, a new prediction from either path is saved with its
actual calculation. Direct inventory estimates from reported counts use
the same history. A known answer, an imagined outcome and a planning
preview leave it alone. Asking the same question twice in succession
with the same evidence records one entry.

| Ask Pi | What to expect |
| --- | --- |
| `What did you predict?` | The most recent prediction and its current standing in plain language. |
| `Prediction history` | The latest eight predictions, newest first, as JSON. |
| `Prediction history 2` | The next eight. Older pages are saved with the managed profile and checked before decoding. |
| `Recheck prediction` | The original calculation, the current result if available and any observations for the original inputs. |
| `Recheck prediction 9` | The first entry on page two. Entries are numbered from one, newest first. |

The recheck reports two independent results. The rule can be
`unchanged`, `refreshed` with different support for the same number,
`revised` to a different number or `withdrawn`. The original prediction
can be `unobserved`, `confirmed`, `refuted` or have `conflicting` readings.
For example, an observation can confirm one invoice even if a later
correction invalidates its pricing rule. The `changed_sources` list identifies
which lessons have different evidence. A recheck leaves history intact.

With curiosity enabled, `Sleep` can test a recent prediction against a
local pair table. If the table only covers the intermediate rate, Pi can
test the rate at 126 and 4. That measurement counts toward the rate
lesson. The invoice remains unobserved until someone checks it directly.
The [experiment tests](../tools/test_cognition.py) exercise both cases.
`Curiosity off` disables automatic checks. Movement during sleep requires
the separate `Body curiosity on` setting.

### Practice and saved programs

On a fresh start or after a completed schedule, the host and Softwell
[recheck chat discoveries](../tools/test_mind_memory.py) against current
examples before practice. Each keeps its own vocabulary indices, counters
and schedule. At a mid-run restart they keep the schedule, withdraw unsupported
episodes and refresh affected search priorities before the next attempt.
New discoveries can enter at the next normal learning boundary. Withdrawing a chat rule does not subtract a practice win.
The [self-check and chat](../tools/test_situated.py) use the same saved
observations for walking estimates, search explanations and lesson history.

### How readers handle a correction

Ask `What did you learn recently?` after practice. Managed chat, one-shot
questions and the self-check read Mind's checkpoint with its own word
table. Before the first checkpoint, Pi can use the older episode journal.
Once a checkpoint exists, a stale journal cannot replace it. Softwell
exports its own practice records with a digest tied to the machine image.
Pi replays each source separately and counts a solved task once.

All readers rebuild the current curriculum, including taught tasks. Changing
a lesson can withdraw a result from history before the next practice run.
Checkpoints identify each taught task by its domain and verification
examples. Replacing a task under the same name discards its obsolete
retries while retaining the domain's practice totals. Older checkpoints
can reuse failed teacher attempts when the entire curriculum matches.
Both managed workers adopt updated profile settings between completed
runs. A managed host run keeps its vocabulary in `.pi-profile/pi_vocab.txt`
so its numbered references match the checkpoint. Standalone Mind can use
a different vocabulary path.

A question about one input can have a single answer while the rule remains
disputed elsewhere. In that case Pi may answer that question, but both
workers withhold the general rule and its dependent recipes from practice.
A restored program must expand to the current recipe. Matching the
teaching rows alone cannot authorize a different branch on unseen inputs.
The [memory tests](../tools/test_mind_memory.py) exercise this distinction.

| Component | Responsibility |
| --- | --- |
| [Task execution](../src/pi/tasks.pi) | Resolve meanings, bind observations to inputs and stage a single update. |
| [Cognition](../src/pi/cognition.pi) and [Mind](../src/pi/mindcore.pi) | Recheck observations and program dependencies. A supported discovery can enter overnight replay. A saved episode alone does not promote a word. |
| [Softwell](../src/pi/swguest.pi) | Isolate thirteen private clients. Register programs run the [live simulation](softwell.md#live-simulation). Probes retain a separate working memory area. |
| [Body memory](../src/pi/bodymemory.pi) | Reconstruct the scene, contacts and walks before replacing the current record. |
| [Profile checkpoints](../tools/profile_checkpoint.py) | Recover the corresponding generation of files together, including lessons and saved machine state. |

Run `python3 tools/check_integration.py` to trace native imports and check
the shared Softwell entry points. Add `--json` for each module's executable
targets and possible calls, including [callbacks](development.md#quick-start)
that pass through a task, a measured instrument or a guest assembler.
The [task tests](../tools/test_shared_tasks.py) compare native movements,
observations and saved state with the corresponding individual commands.
The full platform suites also check the compiler, language, probes, body
and checkpoint recovery.

## Profile practice and independent trials

`Run program ask | QUESTION` uses the current conversation and its checkpoint.
An inner task or simulation keeps its clauses. For example,
`Run program ask | Imagine: walk from 9 to 2 | set @a = 7` compares the
same trips as the direct simulation. Nesting another `Run program ask`
still executes just one turn. The native `self ask` reader accepts
quoted questions or individual words. It can read the saved scene and
prediction history without starting a new measurement run. The same
language lessons and corrections apply to spoken questions in both readers.
Explicit prediction and clock commands keep their diagnostic meanings.

A second request to run host Mind waits for the first job in that chat to
finish. The host and managed Softwell profile can consult the demonstration
journal. Replaying a saved instrument reading checks the prompt, setting,
source and returned value. Only a recorded setting can supply evidence.

Independent population, improvement, generations, frontier and replay
trials share Mind's evaluator. They use their supplied examples and
lessons. An open chat cannot add practice wins to a control run. In a
standalone launch with a different vocabulary, Mind leaves the profile's
episode file alone. An explicit lesson file is still a valid input.

`Run a population` selects up to four distinct policies. Each worker
checks that the active settings still match the ones used to choose
the group. The standalone population command keeps its original indices
so earlier control runs can be repeated. A missing profile starts with
the default settings. A malformed policy or a missing explicitly named
trial file stops the trial before training.

When inspecting a saved Mind image, `mindsvc load` previews the same day
as `mindsvc run`, including a pending night. An image without a saved
schedule starts on day one. The preview leaves the source image intact.

Native replay and Softwell rank eligible policies by validation solves,
then practice solves, then lower effort. An exact tie goes to the earlier
candidate in the shared list. Softwell can therefore schedule a cheaper
candidate first without changing the tie break. Both drivers include
retrieval work and release each trial's temporary data before the next.

Practice scores require a current task, a valid program and agreement on
training, held and extra inputs. A replay diary can still show the original
episode count. Independent replay requires a complete trial with day,
night and final records. It rejects traces that rely on managed recall or
contain chat programs without their evidence. Before Pi counts a cached
solution, it checks the program against the current task. If that check
fails, Pi searches again. Old frontier scores and search certificates
must be measured again under these rules.

Both dream drivers evaluate the baseline and each alternative for the
recorded duration. A ten-day frontier trial can therefore inform an
eighteen-day profile without shortening its practice schedule. Explicit
replay checks still reject mismatched durations. Night diagnostics are
saved as a list of lines so that each event occupies one trace record.

The host, Softwell worker and replay engine finish each life with the same
record of solved programs, counts and predictions. Host and Softwell use
the same scorer for each new task. Parallel workers receive complete
program trees, including every argument to a learned word and any literal
tables. They can also read earlier prefix records with the saved vocabulary.
If a worker fails, the host scores the full set sequentially. The comparison
without learned words always starts without analogy sources.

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
