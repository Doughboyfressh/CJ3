# Pi chat guide

[Combine learned words, calculations and physical actions](shared-tasks.md) ·
[Simulated body](embodiment.md) ·
[Instruments](#discover-and-use-local-instruments) ·
[Investigations](#choosing-what-to-measure) ·
[Teaching](#learning-from-numeric-demonstrations) ·
[Simulation](#simulating-changes-and-testing-explanations) ·
[Action costs](#choosing-actions-by-estimated-cost) ·
[Cost research](#learning-costs-from-action-history) ·
[Scheduling](#scheduling-jobs-with-learned-memory) ·
[Measurement operators](#learning-a-measurement-operator) ·
[Transition grammar](#learning-a-transition-grammar) ·
[Search timing](#tuning-transition-search) ·
[Search procedures](#evolving-a-transition-search-procedure) ·
[Missing table values](#predicting-a-missing-table-value) ·
[Reasoning](#reasoning-about-events-in-conversation) ·
[Commands](#other-capabilities-in-chat) ·
[Prediction](#evolving-the-prediction-unit)

## Start Pi

Run `./pi` for a conversation or `./pi ask "QUESTION"` for one turn.
On Windows use `pi.cmd`. The launcher uses Python 3 and builds the native
chat program on first use or after its dialogue sources change. Calling the launcher by its full path from another
directory uses the same checkout and profile. Both modes can teach and save
lessons. Each invocation starts a fresh conversation with the saved knowledge.

The first launch copies existing facts, notes, language and curve lessons,
research records, pending lesson questions, and neuron feedback from `out/`
into `.pi-profile/`. The launcher snapshots legacy repair history before
the first managed checkpoint, including for an existing profile that
has no checkpoints yet. Later launches and rollbacks keep the saved
profile separate from experiments in `out/`.

Chat and its workers use the same checkout even when started elsewhere.
During a managed session, native programs need the session's inherited
lease to use its profile. Use `Run program` inside chat, or let the
session finish before launching an independent process.
If a restore was interrupted, run `./pi` to finish it. A worker left
over from a closed session must restart before it can use memory again.
At a clean start, Pi saves any standalone lessons added to the profile
since the last session. If the working profile directory is missing,
Pi restores its last committed generation before opening chat. A damaged
profile marker stops startup. Rebuilding the binaries preserves the
profile. To refresh the launcher binary after editing the sources, run
`./build.sh examples/native/chat.pi out/pi-chat` (Windows:
`build.cmd examples/native/chat.pi out/pi-chat.exe`).

Ask `List programs` to see native jobs or `List guests` to see [programs
for the virtual CPU](shared-tasks.md#host-programs-and-softwell-guests).

## Following up on an answer

Before answering `Why?` or `Remember that result`, Pi rechecks a
prediction or a saved profile query against the evidence it can read
now. For example, a new observation may contradict the energy estimate
for a walk. In that case Pi asks which result you mean. Ask the original
question again to get a current answer. Reviewing a prediction leaves
the historical record intact and does not repeat the walk.

This also covers estimates, inventory totals and minimum quantities.
If a new lesson changes a rule used in an intermediate calculation,
ask the original question again before saving the result. Unrelated
observations can leave the answer valid.

On the first launch after upgrading, Pi may clear the immediate follow-up
if an older answer lacks the information needed to recheck it. Saved
notes and prediction history remain available.

## Choosing what to measure

Start a conversation with `./pi` and enter these lines one at a time.

```text
Investigate orchard
Probe result 0
Probe result 1
Why?
```

In this example, a green fruit with one stripe means harvest week **35**.
With a red fruit, Pi would ask for its seed count instead. Try
`Investigate freight` and `Probe result 5` for a shipment that needs
just one measurement to identify depot 11. Both examples use fictional data.

You can supply your own table on one line.

```text
Investigate {"rows":[[5,1],[5,2],[8,1],[8,2]],"targets":[11,11,12,13],"budget":2}
```

Each row represents one equally likely possibility. Columns give the
readings you would observe in that situation. The matching entry in
`targets` is the answer. Supply 1 to 12 rows of equal length, 1 to 8
columns, integers from 0 to 1,000,000 and a budget of 1 to 3 questions.
Column prompts count from 1. The explanation numbers rows from 0.

Reply with `Probe result N` using a real reading. Pi answers when every
remaining possibility agrees. It reports an unknown result when it cannot
decide or no remaining row matches. Use `Cancel investigation` to stop.
An unfinished investigation ends when you exit chat.

When the first plan leaves distinguishable possibilities unresolved, Pi
can practice separately and save a better strategy. The learned strategy
survives restarts. `Audit probes` checks limitations without changing it.
`Research probes` runs the experiment on demand. Use `Probe status` to
check the saved program or `Rollback probe search` to remove it. A later
investigation can learn it again. See the
[experiment and its limits](../ARCHITECTURE_PROGRESS.md#learning-which-question-to-ask).

### Optimizing investigations

Use `Optimize Softwell` to test a faster execution plan for investigations.
Pi learns the probe strategy first if needed. It generates execution
schedules, then checks the winner on separate cases. The command also
upgrades a verified older optimization. `Softwell optimization status`
shows the selected program and verified work counts. `Rollback Softwell optimization` removes
only the execution choice and ends any pending investigation. Saved evidence
is rechecked on restart. See [Softwell execution and checkpoints](softwell.md)
for the tests, measurements and batch runner.

## Discover and use local instruments

Ask `List instruments` to see the available simulated benches and measurement
tables, with their input controls or units and their output. For example,
`Read instrument measure/press | 2` measures impressions after two cycles.
`Read instrument bench/studio-lamp | brighten` replays the control from reset.
A direct reading enters the same observation memory that planning and estimation
consult on later turns and after restart. Adding a supported instrument file
makes it discoverable on the next request.

Two-input simulated tables use `.pair` files in `examples/native/measurements/`.
The supplied `pair/packing` instrument can be investigated just by asking
`pack 11 crates with 7 extras?`: Pi measures available settings, learns a
program, and predicts the unlisted setting. Reads use the shared observation
journal, are limited to eight per request, and are invalidated if the source
table changes. Pi favors readings that distinguish competing explanations
or add independent information. If a saved rule depends on a changed table,
Pi can recheck earlier readings within that same limit. A contradiction
stops the recheck. See [the architecture checkpoint](../ARCHITECTURE_PROGRESS.md)
for the file format and measured limits.

### Automatic experiments

With a fresh profile, give Pi these three observations and pause.

```text
Example: pack 2 crates with 3 extras => 15
Example: pack 3 crates with 4 extras => 28
Example: pack 4 crates with 2 extras => 12
```

Pi chooses two more settings from the packing table and reports the
readings. Restart and try `Imagine: pack 11 crates with 7 extras`.
The simulation returns **126** using the rule Pi already learned.
`What did you learn?` shows why Pi picked the topic and which table
supplied the readings.

Automatic experiments are on by default in `./pi`. A new integer example
can trigger an experiment once the topic has three distinct observations
and one matching local table. Before `Sleep` or `Live a day`, Pi can choose
its own topic, including a table you have never asked about. It can also
check a saved rule against an unused setting.

Use `Curiosity status`, `Curiosity off` or `Curiosity on`. The setting
survives restarts. With curiosity off, a direct question can still use
the normal measurement budget. See [how Pi chooses an experiment](../ARCHITECTURE_PROGRESS.md#autonomous-experiments).

Movement requires a separate opt-in. In an active episode, `Body curiosity on`
allows Pi to [test walking costs](shared-tasks.md#let-pi-choose-the-walks)
before the night starts. To try it once, use `Body study 6`. Check the
last batch with `Body study trace`.

## Learning from numeric demonstrations

Give Pi a new wording and an observed answer in chat:

```text
Example: tile a 7 by 3 rectangle => 21
Example: tile a 4 by 8 rectangle => 32
Example: connect 2 racks of 5 channels => 10
connect 3 racks of 8 channels?
```

Pi compares addition, subtraction, multiplication and division in both operand
orders where relevant. It can reuse a rule on new wording once an example
supports the transfer. When compatible calculations disagree, Pi can ask
a question with different inputs and use your answer to finish the original
request. The demonstration history is saved with the profile.

For a compound rule, supply a worked example such as
`Example: from 43 tokens reserve 7 then share among 3 players => (43-7)/3`.
Use two or three separate nonnegative integer inputs. A worked formula must
use distinct input values so Pi can bind each value to its position. Future
questions keep the demonstrated wording and may change the numbers.

### Reusing a learned operation

Pi can infer an integer polynomial from two-input examples and use the
result as a new variable in another lesson. Try this in a fresh profile.

```text
Example: weigh 0 beams with 0 struts => 7
Example: weigh 1 beams with 0 struts => 10
Example: weigh 0 beams with 1 struts => 8
Example: weigh 1 beams with 1 struts => 13
Example: weigh 2 beams with 0 struts => 19
Example: weigh 0 beams with 2 struts => 9
Example: weigh 4 beams with 3 struts => 82
Example: weigh 3 beams with 5 struts => 69
weigh 5 beams with 4 struts
Example: ship 1 beams with 2 struts => 91
Example: ship 2 beams with 3 struts => 181
Example: ship 3 beams with 1 struts => 216
Example: ship 4 beams with 3 struts => 421
Example: ship 1 beams with 5 struts => 136
ship 5 beams with 4 struts
Why?
Learned operations
```

Pi predicts a weight of 126 and a shipping cost of 641. The shipping
rule multiplies the learned weight by five and adds eleven. The operation
names use `@a` and `@b` for the first and second inputs. If a correction
invalidates the weight rule, Pi also withdraws its dependent shipping rule.
Later lessons can reuse shipping itself, up to four levels of calls. Ask
`Why?` after a prediction to see intermediate results in dependency order.
These calculations never count as new observations.

Pi can also discover a repeating position from two counts. For example,
two processes can follow the same five-step cycle and give different
answers at each step. See [the worked example](../ARCHITECTURE_PROGRESS.md#transferring-a-repeating-coordinate)
to teach both tasks, inspect the shared formula with `Learned operations`
and try `Imagine: sort 11 crates with 7 shifts | set @position = 3` without
changing any observations.

The [invoice example](../ARCHITECTURE_PROGRESS.md#learning-a-sequence-of-operations)
shows how Pi can learn to pass a calculated weight into a price rule.
Ask `Why?` to see which inputs each step received.

### Learning two competing rates

Suppose each quote is the cheaper of two offers and the examples leave
out the supplier names. To try the [complete lesson](../examples/competing-rates.in)
in a fresh profile, run `./pi < examples/competing-rates.in` from the
checkout. The lesson teaches the prerequisite arithmetic and then asks
Pi to recover both rates. It saves the examples in the active profile.

If you have already completed the [tally lesson](../ARCHITECTURE_PROGRESS.md#learning-two-coefficients-from-two-rows),
you can enter just the quote examples.

```text
Example: quote 1 boxes with 5 extras => 37
Example: quote 6 boxes with 1 extras => 43
Example: quote 2 boxes with 7 extras => 62
Example: quote 5 boxes with 2 extras => 51
Example: quote 3 boxes with 8 extras => 83
Example: quote 7 boxes with 3 extras => 74
Example: quote 1 boxes with 6 extras => 41
Example: quote 8 boxes with 1 extras => 53
quote 9 boxes with 4 extras
Why?
Search procedures
```

Pi returns **97**. The two offers are `17 × 9 + 4 × 4 = 169` and
`5 × 9 + 13 × 4 = 97`. At three boxes and four extras they tie at 67.
Pi can also learn examples where the higher offer always wins.

`Why?` shows the two calculations and the rows used to recover their
coefficients. `Search procedures` shows the generated decision program.
If several explanations fit, answer Pi's test question with
`Discovery answer: NUMBER` using the observed value. `Rollback search`
restores the previous solver and keeps the examples.

### Learning from a previous solver

Pi can use a verified two-rate lesson to learn a procedure for three
rates. It can then use a three-rate lesson to learn a procedure for
four. To try both upgrades in a fresh profile, run these commands in
order from the checkout.

```sh
./pi < examples/competing-rates.in
./pi < examples/recursive-rates.in
```

If you already completed the competing quotes lesson, run just the
second command. Both save examples in the active profile.
The [second lesson](../examples/recursive-rates.in) includes two questions.

| Question | What Pi learns | Answer |
| --- | --- | ---: |
| `freight 13 cases with 2 labels` | The lowest of three offers, 185, 149 and 305 | 149 |
| `capacity 13 cases with 2 labels` | The highest of four limits, 401, 235, 391 and 355 | 401 |

Ask `Why?` after a prediction to see the rates and the observations
that determined them. `Search procedures` shows which earlier solver
each generation calls. The lesson ends by using the new capacity rule
in a two-step forecast with a budget of four.

Three rates need at least 11 observations and four need at least 14.
Each rate must win at three distinct input ratios in the training
examples. Ties and repeated ratios do not add support. The last two
examples check the result. Both tasks assume the same pair of features
for all rates and a consistent choice of the lowest or highest value.

Use `Checkpoint Pi` before experimenting with `Rollback search`.
Each search rollback removes one solver generation and keeps your
examples. `Rollback Pi` returns the whole profile to the checkpoint.

## Simulating changes and testing explanations

Continue the shipping example in the same profile.

```
Imagine: ship 5 beams with 4 struts | set weigh = 10
Imagine: ship 5 beams with 4 struts | set @a = 3
```

The first simulation holds the weight at 10 and changes the shipping
prediction from 641 to 61. The second changes the beam count, so Pi
recalculates the weight and predicts 321. Combine up to four changes with
`| set`. Use a unique first word or the full upstream pattern from
`Learned operations`. These changes apply only to that simulation.

To see how Pi chooses between explanations, try a new task.

```
Example: mix 1 bags with 1 bins => 2
Example: mix 2 bags with 2 bins => 8
Example: mix 3 bags with 3 bins => 18
Example: mix 4 bags with 4 bins => 32
Example: mix 5 bags with 5 bins => 50
Example: mix 6 bags with 6 bins => 72
Compare models: mix 9 bags with 4 bins
mix 9 bags with 4 bins
```

Here all examples use equal inputs. Both `(a+b)*a` and `(a+b)*b` fit.
In a fresh profile Pi proposes testing one bag with two bins. The rules
predict 3 and 6 respectively. If the observed answer is 6, enter
`Discovery answer: 6`, then `Last experiment`. Pi reports 52 for the
original question. A different reading can eliminate every candidate.

`Compare models` previews one formula per distinct pair of predictions.
It leaves pending questions and observations unchanged. An ordinary
question can request a reading or use a matching local instrument.
Pi rechecks the observations before saving a rule. Ask `Why?` after a
revised prediction to see which example disproved the earlier rule.

## Comparing possible futures

Try this example in a fresh profile. Each round uses some drops and
the resulting bud count becomes the starting count for the next round.

```
Example: grow 2 buds with 3 drops => 15
Example: grow 3 buds with 4 drops => 28
Example: grow 4 buds with 2 drops => 12
Example: grow 5 buds with 3 drops => 24
Example: grow 6 buds with 4 drops => 40
Example: grow 7 buds with 2 drops => 18
Compare futures: grow 3 buds with 1 to 4 drops | 2 steps | budget 5 | maximize
Why?
```

Four drops would give the most buds immediately, 28. That leaves just
one drop for the next round and gives a final count of 29. Pi recommends
three drops followed by two. The count goes from 3 to 18 to **40**.
`Why?` shows each predicted path and its cost.

Pi takes no action and records no simulated result as evidence.
If you observe 18 after the recommended first step, enter
`Example: grow 3 buds with 3 drops => 18`. Pi checks the evidence again
and compares the remaining choices with a budget of two. If you observe
a different number, report that number instead. The new evidence can
rule out every forecast. Use `Cancel forecast` to stop following the
plan. With `./pi` you can also resume it after a restart.

Put a range in either numeric position. The chosen number costs that
many units. The other position holds the current state. Pi can leave
budget unused. With competing rules, `maximize` chooses the best
worst-case final result and `minimize` chooses the smallest possible
upper bound. Later choices can differ only after the readings differ.
Ties favor spending less now.

Use 5 to 128 distinct observations, 1 to 6 steps and up to 8 consecutive
choices. States, choices and budgets are integers from 0 to 1,000,000.
Pi declines the comparison if it cannot check every affordable path
within 8,192 model steps or if any transition falls outside that range.

## Choosing actions by estimated cost

A short plan can be expensive. Pi can learn a cost rule in one
conversation and use it to choose controls on a different simulator
after restart. Try these two runs from a fresh checkout.

```sh
./pi < examples/learn-meter.in
./pi < examples/plan-lift.in
```

The [first conversation](../examples/learn-meter.in) assigns joules to
the meter's output. Pi selects readings from a [simulated meter](../examples/native/measurements/wattmeter.pair),
checks its rule against the examples and predicts 147 joules for
7 amps over 3 ticks.

The [second conversation](../examples/plan-lift.in) asks Pi to raise a
platform. The shortest plan is `boost`. Give the same goal with the
cost of each control described in the meter's input units.

```text
Please raise the platform | minimize joules | 2 steps | boost = 4 amps for 3 ticks | prime = 2 amps for 2 ticks | lift = 3 amps for 2 ticks
Why?
```

| Plan from reset | Meter calculation | Estimated energy |
| --- | --- | ---: |
| `boost` | 4 × 4 × 3 | 48 joules |
| `prime lift` | 2 × 2 × 2 + 3 × 3 × 2 | 26 joules |

Pi chooses `prime lift`. The lift simulator confirms that the platform
rose. The energy figures are predictions from the meter rule. `Why?`
shows the rule, its evidence, the estimated cost of each action and
the recorded outcome.

Prefix the request with `Imagine: ` and change the boost setting to
`2 amps for 3 ticks`. The saved readings now support `boost` at 12 joules.
Imagination cannot collect missing readings, calibrate a sensor or
train a rule. It leaves the original plan available to `Continue plan`.

For another device, use a known effect or `Plan goal 1 for NAME`.
Give a setting for every control in the exact units and order of the
assigned rule. A live comparison can learn a missing rule from examples
or a matching instrument. It can also ask for more evidence. After
supplying it, say `Continue plan`. With `./pi`, this works after restart.
`Cancel plan` clears the request.

The search starts at reset and includes doing nothing. It covers one
to six steps and up to 512 sequences including reset. With explicit
settings, each action has a fixed additive cost. Inputs and costs must be integers from 0 to
1,000,000. Equal costs favor fewer steps, then the bench's control order.
A turn can collect 32 new bench outcomes before pausing. Pi only proposes
actions on these resettable simulators. It does not operate equipment.

## Learning costs from action history

The same control can draw different amounts of energy depending on
what happened earlier. When a simulator has a sequence meter, Pi can
investigate this directly. Leave the control settings out of the plan.

```text
Please raise the platform | minimize joules | 2 steps
Why?
Predict cost for cargo lift | prime lift boost
```

Try [this conversation](../examples/discover-costs.in) with
`./pi < examples/discover-costs.in` in a fresh profile. Pi measures
`boost`, `prime` and `lift` separately. Adding those readings predicts
53 joules for `boost prime lift lift`. The meter reports 146. Pi
searches for a program that accounts for the discrepancy.

Its proposed rule remembers the largest earlier reading. Each new
control costs its own reading plus that remembered amount. Two fresh
checks pass. Here is how it prices a sequence the meter omits.

| Control | Isolated reading | Largest earlier reading | Predicted charge |
| --- | ---: | ---: | ---: |
| `prime` | 4 | 0 | 4 |
| `lift` | 9 | 4 | 13 |

Pi predicts 17 joules and checks that the two controls raise the
platform on the lift simulator. The simulator confirms the effect.
The energy cost is still an estimate. Reversing the controls gives
a different estimate of 22 joules.

| Chat request | What happens |
| --- | --- |
| `Study costs for cargo lift` | Learn a program or test an existing one against an unused reading. |
| `Research costs` | Choose a device to investigate, including an earlier failure that a newly learned program could help solve. |
| `Imagine: Predict cost for cargo lift \| prime lift` | Use the saved program without collecting evidence. |
| `What did you learn?` | Inspect the predictions, measurements and counterexamples. |

To see transfer, start with a fresh profile and run
`./pi < examples/research-costs.in`. The pump problem initially exceeds
Pi's search budget. After the lift lesson, Pi tries its verified
program as a building block. Two new pump readings check the resulting
procedure. It predicts 229 tokens for five controls from a table
containing sequences of at most three controls.

With curiosity enabled, `Sleep` can revisit a cost problem you already
started. A conflicting reading withdraws the old program. When a
bench or meter file changes, Pi requires fresh evidence. Managed
checkpoints include meter readings and programs.

A [meter file](../examples/native/benches/cargo-lift.meter) sits beside
the matching `.bench` file. Its first line names the unit. Each remaining
line contains a nonnegative integer total followed by one to six control
names for ordinary cost research. Including a seven- to nine-step reading
selects the [transition model](#learning-a-measurement-operator) for
that table. Prediction and scheduling requests still take up to six
controls. Supply a separate reading for every control. Use two to six
lowercase alphabetic controls and up to 64 distinct sequences. Pi needs
at least five longer sequences, including two fresh challenges. A study
can take up to 12 readings and test up to 8,192 expressions. The separate
planner limit of 32 new device outcomes per turn still applies.

## Scheduling jobs with learned memory

Run `./pi < examples/schedule-jobs.in` in a fresh checkout. To repeat
the steps yourself, enter these requests in chat.

```text
Study costs for motor
Study costs for bindery
Study costs for workshop
Schedule jobs workshop | pack dry cut pack dry
Predict cost for workshop | pack dry cut pack dry
Why?
```

The motor draws extra energy when its reading changes. After learning
that comparison, Pi can search for a second effect in a bindery. It
learns that the duration also depends on the job two places back. In
the workshop, Pi can add a third effect for a repeated reading two
places back. Each study fits its own coefficients from the local data.
The motor's 17 joules never become 17 minutes.

| Workshop order | Estimated minutes |
| --- | ---: |
| Requested order, pack dry cut pack dry | 287 |
| Best of 30 distinct orders, cut pack pack dry dry | 245 |

`Schedule jobs` keeps the requested number of each job. It compares
every distinct order of one to six jobs, breaking ties in table order.
It uses a verified program without taking measurements. If the program
is missing, out of date or unable to price any order, Pi declines the
comparison. The result minimizes predicted duration on a single serial
queue. It does not account for deadlines, precedence or parallel workers.

For a custom table, put a file like [bindery.jobs](../examples/native/benches/bindery.jobs)
in `examples/native/benches/`. Use a lowercase alphabetic basename up
to 48 letters long with no matching bench. The first line supplies a
unit (seconds, minutes or hours) followed by two to six distinct job
names. Subsequent lines follow the meter format above. Include short
and long traces, changes and repetitions.

In the learned expression, `past(k)` reads the isolated duration k jobs
back. `change(k)` and `repeat(k)` return one for different and equal
readings respectively. Each returns zero for missing history. These comparisons
use durations alone. The [transition model](#learning-a-measurement-operator)
can distinguish jobs with equal durations.
A subsequent `Study costs for workshop` can withdraw an earlier rule on
conflicting evidence. Earlier lessons remain available.

## Learning a measurement operator

Try [the full conversation](../examples/learn-transitions.in) in a fresh
profile with `./pi < examples/learn-transitions.in`. Start with the loom.

```text
Plan goal 1 for loom | minimize joules | 2 steps
Why?
Predict cost for loom | spin weave
```

Both controls use 10 joules in isolation. Three spins use 20 joules.
One spin and two weaves use 36. The sequence of isolated readings is
identical in both experiments. Pi now tests whether the name of the
previous control explains the difference.

The [loom meter](../examples/native/benches/loom.meter) offers no two-step
measurements. Pi generates a procedure to recover the charge for each
ordered pair from longer sequences. In the formula it prints, `M(abb)`
means the total for one `a` followed by two `b` controls.

```text
Charge for b after a = ((M(b) + 2*M(abb)) - (2*M(a) + M(bbb))) / 2
```

For `weave spin`, this gives `(10 + 2*18 - 2*10 - 20) / 2 = 3` joules
for the spin. The initial weave adds 10, so Pi estimates **13 joules**.
Reversing the order gives **29 joules**. Pi checks the two-step goal
separately on the loom simulator.

Use `Study transitions for NAME` to try this model directly on a new
device or job table, including one with different isolated prices.

```text
Study transitions for press
Research costs
Schedule jobs press | print fold cut print
```

The press uses the loom's formula with its own timing measurements.
The first study uses all 12 readings to fit the three-job table.
`Research costs` finishes the two independent checks in this fresh
profile. To resume a specific task, repeat its study command. Pi
estimates 15 minutes for `print cut fold print` across 12 possible orders.

```text
Study transitions for dryer
Study transitions for furnace
Predict cost for furnace | bake warm bake
Why?
```

The dryer offers four-step probes and the furnace offers five-step
probes. Pi can edit an earlier formula and test it again. The example
ends with `13 + 19 + 17 = 49 minutes`. The model assumes a separate
initial price followed by charges that depend only on adjacent controls.
A later study can withdraw the model if a fresh reading disagrees.
For longer memory effects, see [cost research](#learning-costs-from-action-history).

## Learning a transition grammar

Run `./pi < examples/transition-grammar.in` in a fresh profile or try
the [conversation](../examples/transition-grammar.in) one turn at a time.

```text
Study transitions for loom
Study transitions for dryer
Transition grammar
Study transitions for furnace
Transition grammar
Study transitions for weaver
Predict cost for weaver | weft warp weft
Why?
Schedule jobs weaver | weft warp weft
```

After the first two lessons, Pi has a possible edit. It waits for
the edit to reproduce the furnace formula before using it. Ask
`Transition grammar` again to compare that verified formula with the
next one Pi would try. This edit lengthens the runs of `b` and
increases the term counts and divisor together.

The [weaver](../examples/native/benches/weaver.jobs) offers eight-step
measurements. Pi applies the edit three times to the five-step furnace
formula. It checks the arithmetic at every step. Only the last formula
needs new measurements.

```text
Charge for b after a = ((7*M(abbbbbbb) + 6*M(b)) - (7*M(a) + 6*M(bbbbbbbb))) / 7
```

For `warp weft`, the charge is `(7×61 + 6×14 − 7×8 − 6×63) / 7 = 11`
minutes. After two fresh checks, Pi can price `weft warp weft` at
**27 minutes** and find a cheaper order, **23 minutes** for
`weft weft warp`. The weaver keeps its own verified prices after restart.

Pi rebuilds the rules from verified lessons in the current profile.
Changing a source table or rolling back a lesson can remove a rule.
If you studied the weaver too early, try `Research costs` after learning
the missing lesson. See [how Pi tests a rewrite](../ARCHITECTURE_PROGRESS.md#learning-a-transition-grammar).

## Tuning transition search

Run `./pi < examples/tune-transitions.in` in a fresh profile. This
[example](../examples/tune-transitions.in) teaches seven instruments
and asks Pi to time two ways of finding formulas. You can also use
these commands after your own lessons.

| Request | What Pi does |
| --- | --- |
| `Tune transition search` | Replay earlier tasks with the formulas that were available at the time. Compare the two search orders and save a choice only if it passes the tests. |
| `Transition search` | Show the active rule and the cost of each search order on the replayed tasks. |
| `Study transitions for lathe \| 50 ms` | Allow up to 50 ms for finding and proving a formula. A late formula cannot trigger further measurements. |

Both orders try an exact match first. **Transfer** then tries learned
rewrites and edits. **Early enumeration** first builds simple formulas
from the available probes. It can pause for transfer and resume at the
same point. The two orders have the same 8,192-proposal limit.

An open probe starts and ends on different controls. Pi considers
patterns that work for every ordered pair. For example, `aabb` repeats
each control twice in a row. Pi can learn a cutoff on the length of
these repetitions. In one run it chose early enumeration up to four
repetitions and transfer above four. The lathe study then predicted
**36 minutes** for `face cut face`.

Timing depends on the machine and its current load. Pi needs at least
four verified tasks that each had three or more earlier procedures.
If it finds no stable improvement it keeps the current settings. You
can repeat tuning later. Changing a supporting table or rolling back
the lessons can deactivate a saved rule.

The optional limit accepts 1 to 1,000 ms and applies to a new formula
search in that study. Loading teachers, taking readings, checking the
fitted prices and saving the result take additional time. A search can
finish its current operation past the limit. Repeat the study with a
larger budget or omit the limit to retry. Existing measurements remain
available. See the [timing comparison](../ARCHITECTURE_PROGRESS.md#choosing-a-search-order-under-a-deadline).

## Evolving a transition search procedure

Try `./pi < examples/evolve-transitions.in` in a fresh profile. The
[example](../examples/evolve-transitions.in) teaches Pi two short
experiments. It learns how to cancel one repeated charge, then tries
a longer problem on the tumbler. Its first procedure runs out of
options. The second learns another cancellation and `Research costs`
reopens the stalled problem. Pi predicts **364 minutes** for
`rinse dry rinse`. After studying the pinwheel it can also cancel a
reverse transition and predicts **204 minutes** for `wind turn wind`
on the twisting machine.

| Request | What changes |
| --- | --- |
| `Evolve transition search` | Try one new instruction from a verified lesson. Save it only after checking earlier solutions and new probes. |
| `Transition procedures` | Show the lessons and the instructions learned in each generation. |
| `Rollback transition search` | Remove the latest search procedure while preserving observations and independently verified cost tables. |
| `Rollback Pi` | Restore the entire bookmarked profile, including its procedures and measurements. |

Ordinary studies try an exact formula first, then the active procedure,
then the existing search orders within the remaining budget. The
procedure takes control sequences as input. It cannot see prices. A
new table still needs two successful predictions on fresh measurements.
A changed or missing source disables the procedure. The search can
learn up to three cancellation instructions for this transition model.
See [how the generations are tested](../ARCHITECTURE_PROGRESS.md#evolving-a-transition-search-procedure).

## Predicting a missing table value

Run `./pi < examples/grid-search.in` in a fresh profile or try these
turns. The rental table lists prices for some rooms and time slots.
It has no entry for Maple on Friday.

```text
Learn grid search from studio
Study grid rentals
Learn grid search from lofts
Grid procedure
Study grid rentals
Predict grid rentals | maple friday
Why?
```

The first lesson teaches Pi to complete a rectangle from three cells.
The first study fails because the rental table has larger gaps. The
lofts lesson teaches Pi how to reuse its first calculation on a longer
path. It checks the result against three reserved rental prices. Pi
can now trace seven known prices through shared rooms and time slots
to estimate **67 credits**. `Why?` shows the cells and calculation.

`Imagine: Predict grid rentals | maple friday` uses only a verified
study. `Rollback grid search` removes one generation and suspends
studies that require it. `Checkpoint Pi` and `Rollback Pi` include both
lessons and studies. If a source changes, restore the original file
or roll back the affected lesson and learn again.

To add a table, put a file like [studio.grid](../examples/native/measurements/studio.grid)
in `examples/native/measurements/`. The first line is the unit. Each
remaining line gives a positive integer through 1,000,000, a row label
and a column label, separated by spaces. Use up to 64 distinct cells
in 8,192 bytes. Names start with a lowercase letter and may also contain
digits or hyphens. File stems allow 48 characters, units and labels 24.
Use `List instruments` or `Read instrument grid/studio | bay monday`
to inspect the available readings. Direct reads are logged separately.

A profile can retain three rule families, each with an optional recursive
step. These include sums, products and products with a fixed fee. The
fee can differ across tables. Pi needs two informative rectangles to
calibrate it, then at least two fresh predictions to verify it. If
several active rules pass, Pi declines to choose one. An estimate also requires two checks in the
relevant part of the table. Arbitrary price changes at an unlisted
setting cannot be inferred. See [the search and evaluation](../ARCHITECTURE_PROGRESS.md#learning-to-complete-sparse-tables)
for the limits.

## Learning which measurements to take

Pi normally uses the first two available rectangles to estimate a table's
fixed fee. If the second tells it only what the first already did, the
study can fail. Pi can learn a procedure that uses the first result to
choose the next measurement. To see this on three tables with identical
initial readings, run the [demo](../examples/calibration.in) in an
isolated profile.

```sh
./build.sh examples/native/chat.pi
python3 tools/benchmark_calibration.py out/chat --demo
```

The first study of `alpha` fails. Pi then uses its verified lesson to
create practice trials and tests the resulting procedure on a separate
table. On all three targets it starts with `b1 n1`. After reading 14
it picks `b3 n3`. After reading 26 or 34 it picks `b2 n2`. It predicts
the hidden prices of **17, 32 and 42 credits** and shows the two other
cells it checked on each table.

After learning a fixed-fee rule, use `Evolve calibration` to let Pi pick
one unused local test, or `Evolve calibration from grid/NAME` to name it.
A rota can also serve as a test using `rota/NAME`. The new procedure
must verify a table that the original pair could not. A `Solve rota`
request can trigger this experiment while keeping the requested worker
and job pairs out of the test. `Calibration status` replays the evidence.
`Rollback calibration` removes the procedure. Studies that used it need
the procedure again or a fresh study. Earlier fixed studies still work.
See [the controlled comparison](../ARCHITECTURE_PROGRESS.md#learning-a-two-reading-calibration-procedure)
for the measurement budget and limitations.

## Learning across tables and schedules

In a fresh profile, run `./pi < examples/autonomy.in` or enter these turns.

```text
Solve rota dispatch | wrap stack load | setup prep
Why?
Method status
```

Pi chooses independent lessons and checks, studies the requested rota
and learns each worker’s setup times. It then retries the original jobs.
The [demo](../examples/autonomy.in) returns **87 minutes** with Ben
stacking, Cal loading and Dee wrapping. Picking the fastest workers
for the jobs first costs 114 minutes even in their best order. `Why?`
shows which estimates depend on a shared rule and how each setup charge
was calculated. A worker-specific exception on an unmeasured pair could
change the optimum.

With curiosity on and no saved method history, an unanswered
`Schedule rota` can start the same investigation. Once a method history
exists, including after rollback, `Schedule rota` uses verified studies
only. Use `Solve rota` to request research explicitly, even with
`Curiosity off`. A failed investigation can save one request across
restarts. Add the missing evidence and say `Resume rota`. Changing the
requested rota itself requires a new request. `Cancel rota` clears the
pending request and keeps completed work.

To see the separate stages, start with a fresh profile and enter these turns.

```text
Research methods
Method status
Study rota dispatch
Schedule rota dispatch | wrap stack load
Why?
Study grid boards
Predict grid boards | slim ecru
Why?
```

Pi learns two different arithmetic rules. One helps predict room prices.
The other starts with [panel areas](../examples/native/measurements/panels.grid).
A [workshop](../examples/native/measurements/workshop.rota) has too few
readings for the three-cell calculation. Pi searches for a way to repeat
the calculation, checks it on reserved timings and tests it on separate
tables. That learned step lets Pi estimate **44 cm2** for an unlisted
board and schedule three jobs in **58 total worker-minutes**. Ask
`Why?` immediately after either answer to see the arithmetic.

For a controlled run, start with a fresh profile and run
`./pi < examples/methods.in`. Its key command is
`Research methods from rota/workshop | grid/boards`. List one to six
space-separated instrument IDs on each side. The left side teaches and
the right side tests. Automatic selection considers up to 32 distinct
sets of labels and settings, ignoring renamed copies. It ranks lessons
by the number of independent examples and takes up to three short and
three long lessons. Sparse tables can serve as tests. If every table
can teach, Pi reserves smaller ones before fitting. Goal-driven research
excludes the requested rota and copies with the same worker and job pairs.

Research publishes the batch only if every test passes, each new active
rule adds coverage and earlier experimental results survive. It does
not save a study for future queries. Use `Study grid NAME` or
`Study rota NAME` first. `Method status` replays the comparisons.
A changed teaching file disables dependent rules. A changed test file
prevents rechecking that experiment and blocks further promotions.
`Rollback grid search` removes the latest method and any experiment
that depended on the removed history. Use `Checkpoint Pi` before a
batch and `Rollback Pi` to restore the whole profile in one step.

Add a schedule like [dispatch.rota](../examples/native/measurements/dispatch.rota)
beside the grid files. Put `minutes` on line one and a worker, a job
and a positive integer duration on each subsequent line. The same size
and naming limits apply as for grids. Each listed worker is eligible
for every job. Missing pairs mean unknown durations. Pi requires a
measured or verified duration for every candidate before it compares
assignments. It minimizes the sum of minutes across one to six distinct
jobs and at most 32 workers, with at most one job per worker. Ties go
to the alphabetically first worker sequence in the requested job order.

For joint planning, append `| setup PREFIX`. Supply one setup-only
[sequence meter](../examples/native/benches/prep-ben.jobs) per worker
under `examples/native/benches/PREFIX-WORKER.jobs`. The first line
gives `minutes` followed by the job names. Each subsequent line gives a
cumulative setup time and a sequence of jobs. Exclude labor time. Each
worker’s charge is the increase on their own meter when their job is
added to the preceding sequence, even if other workers did those jobs.
Pi can study each meter for up to three rounds of 12 readings. It checks
all orders of up to four distinct jobs with at most eight workers.
Ties go first to the alphabetical job order, then to the worker sequence.

## Remembering and correcting answers

`Why?`, `Remember that result` and a correction such as `No, it should be 68`
refer to the same answer. After a grid estimate or schedule, a bare
correction asks for the word, inputs and answer. It leaves earlier
arithmetic lessons unchanged. A refusal clears the previous result.
The managed launcher saves the result, explanation and correction target
together across restart and profile rollback. Reissue the last question
when upgrading an older profile with separate answer fields.

## Continuing improvement and pending plans

Each `Improve yourself` job tries a previously untested change to the
current policy. The profile remembers completed trials across restarts.
A candidate must retain each previous validation success and verified
practice task. A final comparison can veto the change. Use `Checkpoint Pi`
before an experiment if you also want to rewind the trial history.

After a replay deployment, `Run the frontier check` compares the winner
with an earlier score from the same evaluation. A lower total restores
the previous policy. A different suite or duration leaves the decision
pending and blocks another promotion. A completed evaluation with no
prior score leaves the winner active and marks it unverified. The
frontier check needs its separate evaluation file.

A pending plan can resume after restart. For example, enter
`Plan goal 1 using events on`, then give `outcome 0`, `outcome 1` and
`outcome 1` in response to the three questions. Pi reports `plan on`.
Use `What do you need?` to recover the pending question.

When a new rate model also fits an older polynomial lesson, Pi can
ask for a value where the two predictions differ. While the question
is open, the old prediction and operations that depend on it are
withheld from simulation, planning and nightly learning. Use
`Discovery answer: NUMBER` to supply the missing observation.

## Reasoning about events in conversation

Tell Pi `We have 18 screws. Seven more were promised. How many can we use now?`
Pi reports 18. Say `They just arrived` and it reports 25. Ask `Why?` for
the calculation. Given `Assume 2 washers per 1 screws`, asking
`Using our inventory, how many washers?` uses the available screws.

To plan with a learned rule, tell Pi what the result counts. With the bundled
packing simulator, try these turns in a fresh profile.

```
Use pack to estimate parcels
Find the fewest crates from 1 to 20 for at least 120 parcels
Seven
Why?
```

Pi asks for extras. With seven extras the first setting that meets the goal
is 11 crates, yielding 126 parcels. After restarting, say `We have 11 crates`,
then `We have 7 extras`, then `Using our inventory, how many parcels?`.
Pi checks the same program against the current evidence. See
[planning with discoveries](../ARCHITECTURE_PROGRESS.md#planning-with-discoveries)
for chaining, evidence checks and limits.

Pi can also infer how an unfamiliar verb changes a count. After
`Three screws were daxed`, report the new total with `We now have 22 screws`.
After `Two screws were daxed`, report 20. In a new conversation, Pi can use
those observations to predict what happens when four batteries are daxed.
It considers three effects: add the stated quantity, subtract it, or leave
the count unchanged. Conflicting observations withdraw the prediction.
After a discrepancy, Pi shows the starting count, prediction and observed
outcome, then asks you to check the starting count. Reply with a number.
After restarting, ask `What do you need?` to resume that check. A corrected
starting count can restore the rule. Pi also asks for confirmation when one
prediction supplied the starting count for another lesson.
Current stock belongs to the conversation. Verb observations persist in the profile.

## Estimates from counts and observations

Ask `About how many pianos?`, then supply scenario assumptions such as
`Assume 1200 people`, `Assume 3 people per 1 household`, and
`Assume 2 pianos per 100 household`. Pi resumes the question as each
assumption arrives. Ask `Why?` to see the unit conversions behind the
estimate of eight. Keep unit names consistent. Updating an assumption
recalculates the answer. `Clear estimate` clears the current scenario.

You can also supply observations such as `I counted 12 seats in 3 vans`.
If the same ratio holds across at least three distinct group sizes, Pi
can reuse it after a restart, including in reverse or as one step of a
longer calculation. A contrary observation withdraws the fitted rate.
These estimates depend on the assumption that the observed rate continues
to apply. Explicit scenario rates take priority over fitted rates.

For simulated measurement tasks, ask `How many impressions in 7 cycles?`.
The press table omits that setting. Pi discovers the instrument by its
input and output units, chooses settings spread over its range, fits an
exact model, probes further settings, and estimates 63. Its selected
observations can be reused across restarts. Try `Test whether impressions = 3x for cycles`
to search for a measured counterexample. A matching finite set of
measurements is reported with the number of settings checked.
Changing the underlying table
invalidates the saved measurements for that instrument. Instrument files
in `examples/native/measurements` have an `input | output` header and
one positive integer setting and nonnegative integer output per row.
When needed, Pi can investigate a chain of instruments to reach a goal.

When a constant rate fails, Pi also tests polynomial laws up to degree
three. Each candidate must fit every distinct observed size, with at
least two sizes beyond those required for interpolation. Fitted laws
can be used by name in later calculations, derivatives, or equations,
such as `Differentiate impressions(x)`. Estimates and their derivatives
are conditional on the fitted models.

## Attributed knowledge

Tell Pi `According to Fieldbook, Kiri is a glider.` and
`According to Manual, a glider can float.` A later question such as
`Can Kiri float?` can use both statements, with the premises and their
sources shown in the answer. A source supporting the opposite ability
produces a conflict report. Source names identify supplied statements.

## Exact mathematics

Try `Calculate -2^2 + 5/3`, `Differentiate (2x+1)^3`,
`Integrate 3x^2+1/2`, `Solve 6x^2+5x-6=0`, or
`Verify identity (x+1)(x-1)=x^2-1`. Ask `Why?` for the calculation.
Pi normalizes polynomials in one variable over rational coefficients.
Equation solving covers real linear and quadratic equations, including
irrational roots. Input expressions have bounded size and degree.

## Checking an argument

Try `Check argument: If rain then wet streets. Wet streets. Therefore rain.`
Pi treats each clause as a proposition. It checks all truth assignments,
shows a counterexample if the conclusion can be false, and reports
inconsistent premises separately. Use `and`, `or`, prefix `not`,
`if ... then ...`, and parentheses. This checks the stated logical form.
Whether the premises are true in the world needs separate evidence.

## Probability with incomplete observations

Record disjoint groups with a common label set, for example
`Cohort bench | flagged | 5 | signal, fault`. Re-enter a group name
to replace its count and labels. Omitted labels remain unknown. Ask
`Probability of fault given signal in bench?` for the exact fraction
or the range allowed by the records. In a follow-up such as
`Is the probability of fault given signal in bench above 20%?`,
Pi checks whether missing labels can affect the decision. If it asks
how many cases have a label, answer `3 of them`. The counts persist,
and Pi recomputes the original question. These are frequencies within
the recorded groups.

For named individuals, enter `Case fleet | Kiri | tested`. When a query
needs a missing label such as `can float`, Pi checks its attributed facts
and follows their inference rules. Try `Probability of can float given
tested in fleet?`. The result includes the supporting statements. Conflicting
sources leave that case unresolved. If a new attributed statement settles
a pending named-case question, Pi resumes the decision in the same turn.

## Weighted decisions

In chat, try `decision matrix | cost=2, time=1 | Bus=9,4 | Train=6,8`. Enter an importance weight (0–100) for each criterion and rate each option in the same order (0–10). A higher rating always means a better outcome, so the cheaper option gets the higher cost rating. Pi shows each calculation and reports all options tied for first.

## Autonomous investigation

Say `investigate on your own` to start one experiment in Pi’s integer-program
world. Pi generates a hidden arithmetic program, ranks inputs by disagreement
among 584 candidate programs, and observes the result of each selected input.
When the survivors agree across the probe range, it checks the shortest survivor
on six reserved inputs and saves a passing rule. Say `use discovery on 7` to
evaluate the last saved rule. Another investigation advances the generator to
a new episode. The experiment language and the probe-selection criterion are
supplied by the software.

## Native chat

Build `examples/native/chat.pi` and `examples/native/ask.pi` with the build
script for your platform. From the repository root, run `out/chat` and enter
`Tom is Bob's parent.` and `Bob is Ann's parent.` on separate lines. After
ending input, `out/ask "Who is Ann's grandparent?"` answers
`Tom is Ann's grandparent.` Both commands use the profile's `chat_facts.txt` (`.pi-profile/` with the `./pi` launcher; `out/` for standalone runs). Chat
also supports `--remember NOTE` and `--recall QUERY`, which use a separate
plain-text notebook at the profile's `brain_memory.txt`. On Windows use the .exe files.

In ordinary chat, enter `The sum of nells for 2 and 3 is 10.` Pi asks for
their product. Reply `24`, restart chat, and ask `What's the product of nells
for 2, 4, and 6?` Pi answers 384 and shows the transformed inputs 4, 8, 12.
Chat saves observations in the profile's `chat_lessons.txt`. Chat also saves its pending question and the original request in
the profile's `chat_questions.txt`. After a restart it repeats the pending question.
Reply with a signed integer, or type `cancel` to clear it across sessions.
When the clarification settles an earlier question, Pi answers it immediately.

To correct a numeric prediction, reply `No, it should be 12.` Pi records the
corrected result for the same word, operation and inputs, then fits the rule
to the saved observations again. The correction applies to the immediately
preceding prediction in this chat. After changing subjects or restarting,
give the observation explicitly.

Chat uses Pi's native English fact and question grammar. Use `chat memory` with the same arguments as [`heed memory`](development.md#quick-start) to teach
and apply executable rules. Both commands share the same lesson reader and
can take turns updating the same file.

In the same chat, teach spatial operations by showing input and output grids.
Separate columns with commas and rows with slashes.

```text
Navo maps grid 1,1/2,3 to 1,1/3,2.
Zemi maps grid 1,1/2,3 to 1,2/1,3.
Apply navo, then zemi to grid 1,2,3/4,5,6.
Reverse the order.
```

The two results are `[[3, 6], [2, 5], [1, 4]]` and `[[4, 1], [5, 2], [6, 3]]`.
Chat keeps the last successful transformation and its original input during the
conversation. The learned operations persist alongside arithmetic lessons in
the profile's `chat_lessons.txt`. Heed can use that same file with `heed grid`.

Teach a list operation with `Biggest first maps list 2,1,3 to 3,2,1.`
Then `Apply biggest first to 4,9,1.` returns `[9, 4, 1]`. Chat reads a flat
input as a list and slash-separated rows as a grid. Specify `to grid` for
a single-row grid. A phrase can have a different learned meaning for each
input type. Both support sequences and the follow-up `Reverse the order.`

### Other capabilities in chat

Start chat from the repository root after building it with the normal build
script. These turns use the existing notebook, Tongue, trace planner, research
program, and screen reader.

| Chat turn | Result |
| --- | --- |
| `Remember that my telescope is called Juniper.` | Saves a notebook entry available across sessions and through `--recall`. |
| `Recall my note about the telescope.` | Retrieves matching entries. |
| `Teach language dax => RED` | Saves a phrase and its meaning. A later example with the same phrase corrects it. |
| `What did you learn recently?` or `What have you learned?` | Recheck current lessons and body history. Saved observations lack calendar dates. `What did you learn?` puts earlier job reports under a separate label after the current summary. |
| `Why did you choose that route?` | Replay the most recent clue decision in this episode, including the result if observed. |
| `What skills can you reuse?` | Count saved words on the host and additional words available from Softwell. See how many start active or dormant for lists. |
| `Who are you?`, `Where are you?`, `How are you feeling?` | Ask about Pi's simulated position and current sensor readings. The native self-check reads the same saved episode. |
| `What do you remember about Nova?` or `Can you find Nova?` | Recall the last contact, or request a search that can spend visits. [Try it on the ridge](shared-tasks.md#find-nova-on-a-ridge). |
| `Body terrain rough 2` then `Body study 4` | Set a surface and pack after starting an episode. Ask `What are you learning right now?` or inspect `Body terrain trace`. |
| `How much energy would it take to walk from station 5 to station 11?` | Estimate walking costs without moving. Ask `Why?` to inspect the evidence. |
| `Body trust` or `Body trust trace` | [Review search decisions](embodiment.md#learn-when-to-trust-a-clue), both routes and the contact evidence behind the latest result. |
| `Body call luna`, `Body where luna`, `Body find luna` | [Name and find a crate](embodiment.md#find-a-crate-after-it-moves) by the mark Pi feels on contact. |
| `Body verb busca luna` then `Body do busca sol` | Label a successful direct search and apply the verb to another named crate. |
| `Body visit 6` then `Body teach sava nera` | [Teach movement words](embodiment.md#learn-words-by-walking) from the steps Pi observes in a lift episode. |
| `Body interpret miro nera` or `Body follow miro nera` | Ask for a reading or explicitly carry it out. Plain `Interpret` can also use saved walks when no ordinary translation is available. |
| `Body say PHRASE` | On an active [cargo route](embodiment.md#give-a-learned-instruction), perform a learned sequence of pending deliveries. |
| `Interpret dax twice` | Uses Tongue's rules induced from your examples. Teach examples of “twice” first. |
| `Plan goal 1 &#124; out/queue.obs` | Finds an action sequence from a trace log, or requests a missing observation. An optional third field supplies events already taken. The first line of the log is `events` followed by the alphabet. Subsequent lines contain an outcome (0 or 1) followed by its events. |
| `Research Who discovered Ceres?` | Runs the research program and returns its answer and evidence when available. |
| `Read the screen` | Runs Look on the runtime's screen. Linux uses the modeled desktop. |
| `List programs` | Discovers native source files with a main entry point in this checkout. |
| `Run program tongue &#124; mini` | Compiles and runs the named entry point. Each field after the name is one argument. |
| `Remember that result` | Saves the last program, planning, or language reply to the notebook. |

To plan without preparing a file, say `Plan goal 1 using events on`. Pi asks
for the outcome at reset, then for the outcome of specific sequences starting
from reset. Give each result as `outcome 0` or `outcome 1`. You can ask an
unrelated question and return to the pending experiment. A bare 0 or 1 also
works when no arithmetic clarification is pending. With outcomes 0 at reset,
1 after `on`, and 1 after `on on`, Pi returns `plan on`. Ask `Plan goal 0`
to reuse those observations. A bare `plan` means the starting state already
meets the goal. The inferred model and its observations belong to this chat
session; `Cancel plan` clears them. When starting from a trace file, chat
holds a snapshot and keeps subsequent answers in the session.

Try `Find a way to turn on studio lamp.` in ordinary chat. The planner
gets the available controls from a local simulated instrument. Whenever
it needs a reading missing from the research notebook, it resets the
simulator, replays its chosen sequence, and feeds the measured bit back
into the pending plan. Chat displays the probes and returns `plan brighten`.
Ask `Why will that work?` to see the observation supporting the action.

Try “The studio lamp is dark. How can I light it?” or “It’s stuffy in here.
Can you get the air moving?” on one line. The effect catalog in
`examples/native/benches/outcomes.txt` links request phrases to a device
and desired sensor reading. It contains no plans. Chat can also interpret
a taught phrase that resolves to a catalog phrase. The fan requires
two controls in sequence. When the initial model predicts the goal is
unreachable on a simulated bench, Pi tries further observation-table
checks within its probe budget.

Ask `Please make the ribbon flutter.` to run a calibration inside a
planning task. The vent fan exposes two anonymous sensor bits and a
separate simulated ribbon reading. Pi replays short control sequences,
requests reference readings where candidate channels disagree, checks
the surviving channel on the remaining sampled traces, and plans using
that channel. A fresh session can reuse the calibration for the same
bench definition. Identical channels or a constant reference leave the
calibration unresolved. The language-to-effect description and independent
reference instrument are supplied.

Simulated instruments live in `examples/native/benches/`. For example,
`studio-lamp.bench` starts with `reset dark`. Each following row gives
a state, its binary reading, and pairs of event and destination names.
Pi remembers measured traces for the exact simulated bench definition and
reuses them after restart. If its current model declares a goal unreachable,
it investigates successively longer unmeasured traces. A turn can run up
to 32 new probes. Say `continue plan` to keep exploring with the same goal. An unavailable reading or conflicting
notebook evidence leaves the planner's question open.

Say `Find a way to turn on lamp A.` to start a named plan. Pi treats
`on` as the available event and 1 as the desired outcome (`off` uses 0).
To specify other actions, say `Plan goal 1 for lamp A using events press reset`.
Pi checks saved research for each requested trace, cites the source, and
continues planning. It asks for the first missing or conflicting observation,
then resumes when you answer. Ask `What do you need?` to see the exact
observation currently pending. Research and chat deliver answers to the same
request, which carries the operation to resume. Ask `Why will that work?` to see the recorded outcome for the proposed sequence, or whether Pi inferred it from its model. These commands propose actions from reset.

During a planning question, say `Research plan for lamp A` to identify the
system. Pi looks up the exact question about that system and the requested
event sequence. A recorded answer of 0 or 1 with a source and evidence goes
to the planner immediately. Chat shows the evidence and the next question or
plan. Say `Research plan` for the next observation. If the lookup cannot
supply a sourced binary answer, the question stays open for a manual outcome.

Ordinary turns can also use what Pi has learned. Teach a list operation with
`Pivot maps list 2,1,3 to 3,1,2.`, then give the language example
`Teach language kef => pivot`. After restarting chat, `Kef on 4,9,1`
returns `[1, 9, 4]`. Tongue interprets the phrase and Heed evaluates the
operation on the supplied input. Learned phrases can also resolve to a
sequence such as `pivot then pivot`.

For questions the fact engine cannot settle, chat checks saved research for
the same question and includes its recorded source and evidence. If there is
no matching research, it can return related notebook entries as quotations
under a separate label. Explicit `Research` requests still use the research
program.

Program calls use the local compiler under `out/`, share the checkout's working
directory, and return up to 64 KiB of output. They run with the same file, device,
and data requirements as standalone calls. Child programs receive end-of-input
on stdin. Libraries are reached through their callers. Python experiment drivers
on other branches require their own checkout and dependencies.

### Growing a neural curve in chat

`Teach curve tide 0=0 2=3 4=0 6=3 8=0` learns a scalar function with three hidden
ReLU units. Ask `Curve tide neurons` for its size and `Curve tide at 3` for the
exact interpolated value `3/2`. Teaching another value at the same input corrects
that lesson. Names use letters. Each name has its own lesson file under the profile (`.pi-profile/` with the launcher; `out/` for standalone runs).
Input and output lessons accept integers from −100,000,000 to 100,000,000.

Pi joins consecutive observations with straight lines. Each change of slope at
a breakpoint contributes one hidden ReLU, weighted by the difference between
successive slopes. The network uses the first line as its affine baseline.
Within the observed range this represents the same function as summing all
those weighted ReLUs. Chat stores the breakpoints and selects the active
segment by binary search. Collinear samples require no extra units. The
learner retains original observations so that a correction can restore a bend.
A single example supports only that input. Predictions outside the taught
range are withheld. A lookup also checks the lesson file for changes.

### A shared recurrent unit for checking predictions

Curve learning and goal planning use one scalar state on Softwell's modeled
SSD. If a later observed integer confirms or contradicts a curve prediction
at the same input, the shared unit updates. A planner probe with a known
model prediction supplies the same feedback. The update moves the estimate
one quarter of the way toward 1 for a surprise or 0 for an agreement, rounded
in units of 1/1024. The neutral initial estimate is 1/2. A feedback log in
the profile's `chat_neuron.log` restores the state for new chat sessions.

A score over 1/2 enables one extra conformance probe when the planner reports
an unreachable goal. The checker uses a two-state bound to propose that probe;
this is a search heuristic, not a bound on the actual world. A measured cold
Softwell page read during the gate raises the threshold by 1/8. If an observed
sequence reaches the requested goal from the requested prefix, chat can return
that witnessed plan immediately. The same gate asks for an observed value
when chat interpolates a previously untaught curve input.

Use `Neuron status` to inspect the estimate. For example, teach `ramp` with
`0=0 4=4`, ask for its value at 2, and teach the correction `2=3`.
Then say `Plan goal 1 using events press` and reply with outcomes 0, 0 and 1.
The extra experiment discovers `plan press press`. For a switch that always
returns 0, the extra experiment costs one reply without finding a plan.
This estimate tracks recent prediction errors; its value is not a calibrated
probability for a new domain.

### Evolving the prediction unit

The [prediction unit](../src/pi/chatneuron.pi) tracks feedback from curves, planning, learned numeric programs and inventory. A single Softwell page holds five estimates, the last two errors for each source and 24 one-bit memory cells (296 bytes total). The profile journal stores tagged feedback. Untagged history and repair observations still train the shared estimate.

Pi can [learn a rule](../src/pi/neuronrule.pi) for requesting an extra check during ordinary chat. It compares one or two recent errors with a one-bit memory updated by a binary function of the previous state and the incoming error. Each source supports six candidate updates. Pi fits a rule on 32 observations of the target task. Mind checks the response and any selected update on all four binary input combinations. Pi then freezes the rule for two further blocks of 16 observations. In each block it must predict at least 13 outcomes correctly, improve squared error over the existing predictors and identify more useful than unnecessary extra checks. Feedback delayed across another observation updates the history but stays out of rule fitting and scoring.

Pi can also [build a circuit](../src/pi/neuroncircuit.pi) from three different feedback sources. It can learn a hidden function that combines two signals and passes its result to a third, or use one signal to select between two learned functions. One connection may read an earlier event or a recurrent memory cell. Every connection has to improve predictions on later observations when compared with leaving it out. The [circuit tests and limits](../ARCHITECTURE_PROGRESS.md#learning-connections-between-three-feedback-sources) cover what Pi can currently learn.

An accepted rule can ask for an additional curve observation, planner probe, numeric result or stock count. The answer still requires the usual evidence. Pi retires the rule after a weak block or three net false alarms within a block. Restart and profile rollback reconstruct the rule from the journal.

| Chat command | Effect |
| --- | --- |
| `Neuron status` | Show the original shared estimate. |
| `Neuron evolution` | Show learned inputs, outputs, validation progress, retirements and prediction errors. |
| `Neuron trial on` | Also enable the experimental split routing for this session. |
| `Neuron trial off` | Use only the shared estimate for this session. Feedback still trains the predictors. |

For example, after `Use pack to estimate parcels`, an inventory estimate from two reported counts can trigger a request to check `pack 11 crates with 7 extras`. Reply with `Example: pack 11 crates with 7 extras => 126` only if you observed that value. A minimum search can try hundreds of settings without training the neuron on its own predictions.

On restart, verified extra checks are enabled and experimental split routing is off.

The split trial covers curve and plan feedback. Pi scores each of these bits using the estimates from before that observation. Every 16 curve or plan observations it checks whether each source has at least four examples and each candidate reduces its own mean squared error by more than 1/16 relative to the shared unit. Two consecutive qualifying blocks enable separate predictions starting on the next observation. While split, one block with insufficient coverage or either gain at or below 1/64 restores shared predictions and resets the candidates to the parent. These thresholds and source labels are hand chosen. The trial changes which estimate controls a check. It never changes the verifier.

**First results.** The first design split on noise in 24 of 100 development streams. Requiring two qualifying blocks reduced that to zero. The table uses fresh seeds 100–199, with 100 synthetic streams per row and 256 observations per stream. The source order is random. The rates give the probability of a surprise for curves and plans. Each column reports mean squared error on the same observations, including the initial learning period.

| Surprise rates | Shared | Adaptive | Always separate | Adaptive wins / ties / losses vs shared |
| --- | ---: | ---: | ---: | ---: |
| 90% and 10% | 0.286029 | 0.162719 | 0.105757 | 100 / 0 / 0 |
| 75% and 25% | 0.285961 | 0.280205 | 0.216165 | 54 / 36 / 10 |
| 50% and 50% | 0.285024 | 0.285024 | 0.284952 | 0 / 100 / 0 |
| 90% and 10%, then both 50% halfway through | 0.285394 | 0.238706 | 0.200308 | 99 / 0 / 1 |

The adaptive unit never split on the 100 fresh noise streams. **Permanently separate predictors had lower average error in all four conditions.** The extra delay before a split has a cost. The shared unit remains the baseline for these split tests. These tests measure error prediction, and leave open whether switching improves task completion, preserves useful transfer or saves questions in real conversations.

To reproduce on Linux, run `./build.sh examples/native/chat.pi` then `python3 tools/test_neuron_evolution.py out/chat`. On Windows use `build.cmd examples\native\chat.pi` then `python tools\test_neuron_evolution.py out\chat.exe`. The [tests](../tools/test_neuron_evolution.py) use temporary profiles. They also exercise live chat feedback, restart, rollback, partial logs and both decision paths.

### Repair history in chat

Build `examples/native/heed.pi` and `examples/native/chat.pi` and run chat
from the checkout with Python 3 on PATH. Alternate `repair task slow` and
`repair task fast` to run the two bundled resettable dispenser simulations.
The Python driver in `tools/` chooses a repair strategy from
paired observation costs stored in `.pi-profile/repair_history.sqlite` when using the launcher (standalone runs without a profile use `out/repair_history.sqlite`). Once both
diagnostic outcomes have enough support, it buys an early observation only
when the observed savings would cover the cost. Chat reports the chosen
strategy and the number of times the target was actually observed. The
alternative strategy is measured by replay against the verified inferred
table. Only completed pairs update the cost history.

The shared unit breaks a tie between equally costly strategies (a high
surprise estimate favors trying the pattern library). After a paid probe
with a historical majority prediction, its observed bit updates the shared
unit. An even split produces no prediction feedback. To use a custom
simulation, put `repair_NAME.json` in `out/` following the bundled examples.
The target table supplies reset-and-run outcomes; the selector sees only
those observations. The historical database format and context keys match
the research driver; a matching research database can be used at the same
path. These counts measure simulated target interactions.

- **Language, its own way.** `tonguelib.pi` learns a language from example sentences with no network and
  nothing trained: it keeps the smallest set of readable rules that explains everything it heard, and checks
  each rule against all of it. `tongue.pi` measures it on the SCAN benchmark: from the 422 shortest commands
  it reads the other 20,488 correctly, including every sentence the benchmark's splits hold back. `heed.pi`
  uses the same learner on the mind's own tasks: an English instruction Pi was never given is read as a
  program and run. When it is then shown examples for one it got wrong, it checks its own reading against
  them and mends it (a new word, a wrong order) before it falls back on searching.

### Refining a provisional model

The frozen fraction learner merges `acbc` and `aa` into the same rejecting
state. Appending `c` distinguishes them. The action names and binary labels
are the only information supplied to the learner. The optional refiner looks
for short loops that restore a state elsewhere in the inferred table, then
tries inserting them in observed successful traces where the model predicts
failure. On disagreement, native `states-refine` bisects a counterexample
and adds one distinguishing suffix to the observation table. This is an
experimental strategy for spending a remaining observation budget.

Starting with a fresh log, run from the repository root:

```sh
python3 tools/trace_agent.py out/heed out/fraction.obs --events a b c --goal 1 --finish-model --budget 96 --oracle python3 tools/frozen_tasks.py --observe fraction
python3 tools/refine_model.py out/heed out/fraction.obs --budget 96 --oracle python3 tools/frozen_tasks.py --observe fraction
python3 tools/check_refinement.py out/heed
```

The refiner extends the log in place and charges the original observations
against the same limit. It returns a table only when consistent with all
logged observations. On the fraction task the first challenge found a missed
positive at observation 57. The six-state model finished after 75. Excluding
every trace used by either run, positive recall through length seven rose
from 25/78 to 34/78 with zero false positives in both cases. The probe design
was developed after inspecting this task. In a separate twelve-seed panel of
generated finite machines under a 96-query cap, ten runs yielded both models.
Errors on their 7,243 common unseen length-six traces fell from 74 to 12;
all of that improvement came from one seed. One baseline did not finish and
one refinement did not finish. The baseline stops when it finds a consistent
table and can spend fewer observations. These figures do not establish an
advantage over every alternative use of the remaining budget.

For a cost-matched control, keep a copy of the original 56-observation log
before running refinement. Both arms use the focused suffix splitter. Only
the choice of probe differs. The control tries the shortest unseen trace,
and gets exactly the number of observations the targeted arm used, including
refits. The evaluation excludes the union of both training logs.

```sh
python3 tools/check_refinement.py out/heed --fraction-log out/fraction-original.obs
python3 tools/check_refinement.py out/heed --matched --first-seed 100 --machines 48
```

On the fraction task, each arm spent 75 observations total. Of 52 unseen
positive traces of exactly length seven, targeted probes recognized 20 and
the control recognized 14, with zero false positives in either arm. On 48
fresh finite machines, three initial models exhausted the budget. Among the
45 remaining, targeted refinement completed 38 models and shortest-unseen
completed 40. On all 36 paired completions the error counts tied, totaling
130 errors per arm across 26,032 common unseen length-six traces. The
fraction result does not justify preferring targeted probes by default.
