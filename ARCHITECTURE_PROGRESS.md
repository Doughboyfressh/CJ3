# Integrated architecture continuation

## Current priority

**Phase 1, unification, is active.** Continuity, autonomy, complexity and
generalization follow in that order. The eight research areas below
describe capabilities. Progress on one of them does not finish a phase.

Before moving on, trace each live claim or action back to its observations.
Chat, self-check, Mind, Softwell and the simulated body should agree on the
parts they share after a restart, a correction, a failed verification and
a full rollback. An explanation must use only evidence available when Pi
chose. A tie that changes the action must stop before movement. The
[shared tasks](docs/shared-tasks.md#what-is-shared) describe these boundaries.

### Evidence for Phase 1

| Shared behavior | Check |
| --- | --- |
| One cumulative physical clock spans new scenes and surviving restarts. Chat, self-check and both workers observe the same tick. | [Lifetime and rollback](tools/test_sw_lifetime.py) |
| Softwell executes practice scheduling, supported calculations and the physical transitions used by the simulation. | [Guest execution and native responsibilities](docs/softwell.md#live-simulation) |
| A walk learned by the body reaches chat, the self-check, both workers and a translated delivery. A correction must withdraw it before practice. | [Profile replay](tools/test_profile_unity.py) |
| Softwell can practice first. Chat and self-check replay its verified tasks, count shared solutions once and reject altered records. | [Practice history](tools/test_profile_unity.py) |
| Independent word numbering preserves old memories. A VM-first lesson, two-way exchange, changed evidence and a rollback work across processes. | [Word exchange](tools/test_word_exchange.py) and [index translation](tools/test_word_merge.py) |
| Dormant list programs can solve a new task within the existing search budget. Incorrect examples and a decoy fail. | [Automatic recall](tools/test_model_word.py) |
| Live lift experiments and training change the hidden load and strength through the same Softwell programs. | [Paired trials and independent physical checks](tools/test_sw_world.py) |
| A new explanation for an existing calculation can reopen a question. Chat, simulation and delivery must respect the disagreement until a measurement separates the rules. | [Disputed deliveries and rollback](tools/test_sw_cognition.py) |
| A saved composition can determine delivery count. Disagreement or damage must prevent movement. | [Action from a recalled skill](tools/test_word_transfer.py) |
| Both workers withdraw disputed rules and their descendants. A substituted branch that fits the teaching rows fails replay, while a matching compressed program survives. | [Verified memory](tools/test_mind_memory.py) |
| The host and virtual machine both refresh taught tasks and settings at a completed boundary. Readers recheck a corrected task before the next run. | [Practice](tools/test_sw_mind.py) and [cross-process history](tools/test_profile_unity.py) |
| A walk study checks named inputs across all 66 pairs of stations. Estimates, comparison and movement agree on the physical direction and station limits. | [Walk study](tools/test_walk_study.py) and [walking questions](tools/test_walk_energy.py) |
| A pending question cannot claim an unrelated reply after another reader resolved it. Recovery preserves standalone lessons added before the first managed turn. | [Profile recovery](tools/test_profile_checkpoint.py) |
| A nested question keeps the active conversation. Consecutive host jobs retain both requests. | [Launcher and rollback](tools/test_profile_checkpoint.py) |
| A forged instrument reading loses its influence on a prediction or movement. Restoring the evidence recovers both workers. | [Instrument checks](tools/test_cognition.py) and [worker replay](tools/test_mind_memory.py) |
| Independent scoring excludes ambient discoveries. Changes to an open profile leave the control score unchanged. | [Evaluation](tools/test_improve.py) and [experiment boundaries](docs/shared-tasks.md#profile-practice-and-independent-trials) |
| Higher-order list words retain their callback types during rewriting, recall and Softwell execution. | [Word tests](tools/test_word_merge.py) and [guest comparisons](tools/test_sw_cognition.py) |
| Sequential and parallel runs agree on the tasks solved with a recalled word. A failed worker cannot supply an earlier result. | [Worker handoff](tools/test_model_word.py) and [shared reporting](src/pi/mindreport.pi) |

Both platform suites run these checks. They cover specific behavior,
not every possible use of a program. The [integration audit](tools/check_integration.py)
checks reachability. It cannot establish agreement on a decision.
The managed list search, three-input demonstrations and physical task
language have different limits. Worker schedules, deployment certificates
and standalone experiments remain local to their owners. Phase 1 stays
open wherever shared behavior has not been demonstrated.

## Current goal — embodied learning

Give Pi a simulated body that can sense its surroundings, coordinate movement
through Softwell, learn its changing limits, and carry those experiences into
language and new tasks. The [embodiment roadmap](docs/embodiment.md) connects
the eight stages below to measurable tests. Pi now checks for a change in
rested strength and uses its revised estimate to plan repeated lifts. It
can fit a checking policy from previous job sizes, skip an uneconomical
check and recover from overload during a simulated shift. It can use cargo
as a test load and recover from a failed lift using the loads already
moved in that job. Practice estimates the probability of a gain from
partially observed shifts. Applying that estimate reduces some costs but
can miss gains, so it remains optional. With `Body return`, Pi can spend
one check across two shifts. In 2,880 simulated pairs it found 998 of
1,284 gains, up from 621 with single-shift planning. The second shift
saved more attempts than the first shift cost. When gains were rare,
ordinary planning found more of them. The [comparison](docs/embodiment.md#when-the-same-body-returns)
includes all three policies and their costs. Pi can now carry physiology across
jobs without receiving the simulator's `fresh` or failure-type labels. It uses
rest-and-retry as a causal test: 114 held-out streams produced no false stable
revisions or missed detectable losses, while using 53.5% fewer rests than an
always-recover baseline on loss streams. The cost was 41.1% more lift attempts.
The [causal recovery comparison](docs/embodiment.md#causal-recovery-without-fatigue-labels)
records both results.

Pi can now [learn a lift test](docs/embodiment.md#invent-a-lift-test)
by measuring the consequences of actions in the simulator. It revises
the procedure when rested observations disprove a prediction, compiles
the result for Softwell and retains it in the chat profile. A fourth
counterexample exposed a test that tired the body and distorted the
next measurement. Pi reversed the order of the two probes. It matched
the rested outcomes in 2,100 cases across 70 additional histories and
all 150 trials near the fatigue boundary. A fixed short rule also
matched the 2,100 and used fewer total actions. This experiment starts
at six units and uses a supplied set of possible tests. The next question
is whether the measurement strategy survives different starting limits
and changes to the recovery law.

The [active lift experiment](docs/embodiment.md#learn-from-a-failed-lift)
connects this test to ordinary `Body auto`. After two successful lifts
and a failure, Pi can use the procedure in the current scene, spend
additional actions to check a prediction and use the result to select
the next load. Later episodes can use a corrected program. Physical
state and the pending decision survive a managed restart. The trigger,
verification rule and cargo options are supplied. The experiment covers
a six-unit starting limit and an optional follow-up load.

[Continuous routes](docs/embodiment.md#continue-working-in-the-same-world)
carry that same episode through up to 48 jobs. Softwell compares the
expected benefit of one rested test with its price before each job.
Across five simulated strengths it earned 34 net cargo units versus
31 when checking whenever informative and 20 without testing. Skipping
tests took the fewest ticks. The price rule and uniform prior are supplied.
Pi can resume pending work after restart and use a taught repetition
pattern to request several deliveries. The [language examples](docs/embodiment.md#give-a-learned-instruction)
test transfer to unseen combinations of words and a fixed loop pattern.

[Walking between stations](docs/embodiment.md#learn-words-by-walking)
adds up to 12 visits on the same timeline. Pi can learn two-word
movement phrases from observed steps, ask for a demonstration when
readings disagree and carry the meanings into another episode.
Softwell checks each destination. `Interpret` can recall a meaning
without moving. The direction and distance roles are supplied, while
the word assignments and order are inferred from examples.

[Persistent crates](docs/embodiment.md#find-a-crate-after-it-moves)
let Pi name a mark by touch, remember a location that can become stale,
and learn a word for finding the same crate again. It can apply the word
to another crate after restart. When an unexpected replacement appears,
its old station is a clue. Across 246 offscreen swaps that clue reduced
search visits from 1,422 to 492. Across 978 three-crate rotations it
increased visits from 5,793 to 6,159. The [learned choice](docs/embodiment.md#learn-when-to-trust-a-clue)
now uses eight recent outcomes to choose between two supplied routes.
Softwell compares their estimated chance of success and cost. In a
separate 16-seed study the learner saved 8.2% of planned cost over
always following the clue on rotations with 12 visits. With only three
visits and alternating blocks of changes it missed 76 more targets
across 3,936 searches. A short search can leave a clue untested.

[Shared tasks](docs/shared-tasks.md) take observations into ordinary chat
learning and bring verified results back to the body. Six direct visits
teach a cost for an unseen walk. A learned search can bind the station
where the target was touched to a numeric program, opening a delivery
route on the same clock. The preview defers that calculation until contact.
All thirteen private Softwell clients share an isolated execution boundary.
The native import check accounts for the core modules reached through chat
and the remaining programs independently of the archived experiments.

## Earlier integration

Resumed from `d0fa584` on `pi/adaptive-prediction`. The previous chat's
unpublished continuation was unavailable. The representation experiment
from `c945253` now shares its affine fitting code with ordinary numeric chat.

`src/pi/cognition.pi` now participates in ordinary native chat through
`demonstrations.pi` and `chatlessons.pi`. It uses the existing demonstration
journal, profile, Mind evaluator, independent Pi-in-Pi verifier, shared
Softwell prediction feedback, and `what did you learn?` report. There is no
Python learner or separate model service in the runtime.

Chat discoveries now enter Mind's actual nightly consolidation as verified
episodes. The existing use, compression, and practice-effort gates decide
whether they become library words. The Softwell driver publishes accepted
words with the gate's actual certificates. Chat can inline supported words
from its saved nightly vocabulary as candidates for new discoveries; those
candidates must pass the new task's evidence and independent verifier.

## Eight-stage goal and current evidence

| Stage | Integrated mechanism | Remaining requirement |
| --- | --- | --- |
| 1. Evolving neurons | Curve, planning, math and stock checks can learn a hidden function or a selector across three feedback sources, including a recurrent connection. Each input must improve held-out predictions. | General neuron function/rule/connection invention is unproven. Adaptive routing retains its session trial. |
| 2. Expandable mathematics | Pi can reuse polynomial outputs, learn thresholds and discover repeating coordinates. A second task can reuse a coordinate with different outputs. | Two integer inputs, polynomial degree up to three and periods from two to eight. New cycles need distinct outputs for each position. |
| 3. Executable knowledge | Pi can combine results or pass one learned result into either input of another skill. Chat, nightly learning and memory restore check both sources. Supported nightly words return to chat as candidates. | Up to four levels of named calls on two integer inputs. Sequences require examples of the combined task. |
| 4. Autonomous curiosity | A [scheduling request](#learning-from-a-scheduling-request) can trigger an experiment and retry. Before sleep it chooses a topic, separates competing rules or challenges a saved prediction. | Before sleep, one local pair table with at most eight new readings. No experiments run while Pi is closed. |
| 5. Internal universe | Pi can compare several decisions under a shared budget, adapt later choices to observed results and replan after a real example. Chat also simulates changes to inputs and intermediate results. | A two-input rule, one integer state, up to six steps and 8,192 simulated model steps. Results depend on the available models and the assumed feedback from one step to the next. |
| 6. Algorithm invention | Pi can synthesize inverses, a two-row solver, a decision program for competing rates and measurement procedures for directed transitions. It can [learn a rewrite](#learning-a-transition-grammar) that generates new measurement procedures. Pi can [learn which question to ask](#learning-which-question-to-ask) and [learn how to choose calibration readings](#learning-a-two-reading-calibration-procedure). | The transition model, representation and tests are supplied. The two rates share a pair of features and always return the lower or always the higher value. |
| 7. Recursive self-improvement | A solver can add a feature to its inputs or learn how to pass part of a problem to its predecessor. A verified three-rate lesson can teach the next solver to recover four competing rates. Pi can also [extend a transition search procedure](#evolving-a-transition-search-procedure) from its own unresolved terms. | Each rate family can add two levels. Transition procedures have at most three cancellation instructions. [Sparse tables](#learning-to-complete-sparse-tables) support one recursive extension. Admission rules and evaluators remain fixed. |
| 8. Unified cognition | Chat, inventory and action planning share verified programs. Pi can jointly optimize worker assignments and job order using learned durations and history-dependent setup charges. Host and Softwell share a complete logical-state checkpoint format. Managed chat commits the profile as one generation, including saved machine images, and restores it through one recovery transaction. | Physical storage backends remain distinct. Arbitrary running machine processes, source-code changes, and external effects are outside profile rollback; broad cross-domain transfer remains unfinished. |

These are bounded engineering mechanisms. The eight research goals are not
marked complete. General or superhuman intelligence is not established.

## Try ordinary chat

Start `./pi` and enter:

```
Example: pack 2 crates with 3 extras => 15
Example: pack 3 crates with 4 extras => 28
Example: pack 4 crates with 2 extras => 12
Example: pack 5 crates with 3 extras => 24
Example: pack 6 crates with 4 extras => 40
Example: pack 7 crates with 2 extras => 18
pack 11 crates with 7 extras?
Why?
Imagine: pack 9 crates with 6 extras
What did you learn?
```

Prediction: 126 from `(a+b)*b`; simulated prediction: 90. After restarting,
`pack 13 crates with 8 extras?` returns 168. An actual answer to a previous
prediction trains the shared surprise unit. `Cognition status` reports
verified programs and replay generation. `Rollback cognition` restores the
previous replay procedure without deleting observations or programs.

The checkout includes `examples/native/measurements/packing.pair`, a simulated
instrument for the same wording. In a fresh profile, simply asking
`pack 11 crates with 7 extras?` makes Pi select available settings, measure,
learn, and answer 126. The queried setting and the restart test setting
`13 8` are absent from the table. This tests inference beyond direct lookup,
not measurements of real crates. `List instruments` lists it as `pair/packing`;
`Read instrument pair/packing | 2 3` uses the same observation path.

A `.pair` file's first line is the exact two-slot wording, for example
`pack @a crates with @b extras`. Remaining lines are integer `a b output`
records. Place files in `examples/native/measurements/`; use lowercase letters,
digits, or hyphens for the basename. Before measuring an output, Pi ranks
settings using the inputs, completed readings and candidate predictions. When competing
programs exist, Pi groups them by predicted reading. It prefers the setting
with the fewest possible answers to the original question in the worst
case, then the one separating the most pairs of programs. With no complete
model, Pi can look for missing repeats of a possible cycle. Otherwise it
favors independent constraints for the quadratic and cubic fits, breaking
ties with previously unseen input values.

A pending question can carry predictions across a restart. Only an answer
or an instrument reading enters the observation journal. Removing the
deciding row forces a fresh fit in chat and withdraws the old interpretation
from nightly learning and memory restore. When a new operation offers a
second explanation for an earlier scaled operation, ordinary chat can reopen
the question before returning a disputed result.

When a table changes, an ordinary request can trace a suspended operation
back to the original instrument. Pi rechecks missing settings in dependency
order, stopping at a contradiction. Recovery and new measurements share
eight reads per request. Ambiguous instruments cannot supply automatic
measurements. Simulation and profile restore never trigger them.

`Sleep` runs the existing native Mind night cycle with the profile. Current
discoveries are reverified against current observations before import.
Identical program aliases count once, and invalid interpretations are
removed from the live episode database on reconciliation, including after
restart. Existing mathematical library words remain reusable proposals;
withdrawal of an interpretation does not erase previously learned operations.
The host night saves `pi_vocab.txt`; supported acyclic list-to-integer words
can then help discover a fresh conversational rule. The Softwell driver uses
its existing registry. These are two existing persistence paths sharing the
same night implementation, not a claim that they are one storage backend.
Both now restore saved episodes through `mindmemory.pi`, and the ordinary
`Sleep` entry point enables episode input as well as output.

## Autonomous experiments

[Native chat](src/pi/curiosity.pi) has two opportunities to start
an experiment in an active profile. A new two-input integer example
can extend its own unfinished lesson once three distinct observations
are available. Before chat starts a `Sleep` or `Live a day` worker, it
considers up to 32 unambiguous local pair tables in filename order.
It chooses one topic using these priorities.

1. Separate competing rules if an available reading can distinguish them.
2. Learn a missing rule for a quantity the user assigned.
3. Check a recent prediction against one new reading.
4. Continue an unfinished lesson.
5. Explore an untouched table.
6. Test a saved rule against an unused setting.

For the third priority, Pi checks up to eight saved predictions, newest
first. It skips observed answers and requires the current programs,
evidence and calls to reproduce the original record. It looks for an
unused setting for the final answer, then works backward through the
actual intermediate calls. If an invoice for five beams and four struts
used a weight of 126, Pi can check the rate for 126 grams and four struts.
This tests the rate step alone.
`Recheck prediction` still shows the invoice as unobserved. Other ties
use table order.

The planner receives settings, observed rows and proposed programs.
It chooses a setting before the instrument returns its value. Without
a target question, Pi ranks tests by how many pairs of candidate rules
they separate. When no candidate fits yet it looks for missing repeats
or independent constraints. Predicted readings must agree in both
evaluators. Only a successful read adds an instrument observation.

An experiment stops after at most eight readings. Each new row prompts
another check against the current journal. Chat and automatic experiments
share the search, independent verification and admission code. A failed
prediction can withdraw a rule and its dependents before the night imports
episodes. When evidence is insufficient the journal survives for a future
attempt. Automatic experiments never open a pending question or supply
an answer to one. Their forecasts appear in `What did you learn?`, leaving
`Last experiment` available for the user's model comparison.

When Pi has learned to compare a polynomial with competing rates, a new
observation also changes the evidence for that comparison. A verified
answer, inventory estimate or experiment saves the updated comparisons
for the rules it used, so the night worker can replay the same calculation.
Previews leave the saved evidence unchanged. Losing the instrument reading
invalidates a comparison that depended on it.

The [chat tests](tools/test_cognition.py) give three examples of each of
12 quadratic rules to fresh profiles with curiosity enabled and disabled.
Each simulated table covers inputs from zero through six. The enabled
profiles select five more readings each, then correctly simulate all
36 input pairs across the 12 tasks outside the tables. The disabled
profiles abstain on all 36. This tests what Pi learns before a prediction
request. Answering a direct question can still trigger measurements in
either mode. The [managed profile tests](tools/test_profile_checkpoint.py)
check topic selection, nightly import, counterexamples and rollback.

## Comparing possible futures

[Compare futures](docs/chat.md#comparing-possible-futures) treats one input
as the current state and the other as a choice whose value is its cost.
The result becomes the next state. This feedback assumption comes from the
command. Examples teach the transition rule. Pi cannot establish that the
same rule will keep holding outside its observations.

The [native planner](src/pi/futures.pi) shares the bounded candidate
search with `Compare models`. It excludes the task and its descendants
as sources, and includes a previously saved solution if it still passes
the current evidence and dependency checks. Pi verifies each candidate
against the observed rows, then checks each simulated transition in two
evaluators. It declines to rank plans on search overflow, an invalid
transition or a disagreement between evaluators.

For each affordable choice the planner groups the candidate rules by
their predicted next reading. All rules in a group share the same next
decision. Rules stay fixed along a path and separate groups can choose
different actions. The planner maximizes the lowest final state or
minimizes the highest, breaking ties with the smaller current spend.
It reserves the minimum required for later steps. Counting affordable
prefixes times the number of models before simulation keeps the whole
comparison within budget.

The [chat tests](tools/test_cognition.py) enumerate complete action
sequences for 12 quadratic rules, two horizons and both objectives.
They check every first choice and the full winning path in all 48 cases.
In a separate two-rule test, the best fixed pair guarantees 27 within
those models. Spending zero first gives a reading of 16 or 17. Spending
three after 16 and zero after 17 gives final states of 49 and 33.
When both rules instead predict 12, choosing different follow-ups would
incorrectly raise the forecast from 23 to 28. The test checks that Pi
uses a single follow-up in that case.

Forecasts never supply observations. A matching numeric `Example` goes
through the normal journal once, even when it also answers a pending
discovery question. Pi searches again from the reported result with
the remaining budget. [Managed profile tests](tools/test_profile_checkpoint.py)
cover restart, cancellation and rollback of that conversation.

## Learning connections between three feedback sources

The original shared and single-source estimates keep training. A second
learner in the same native prediction unit can add a check when it finds a
pattern across three sources. For example, a stock prediction might be less
reliable when an odd number of the last curve, plan and stock predictions
were wrong. Pi can generate two connected gates to express that dependency.

- Pi fits on 32 timely target observations after three histories exist. It
  tries up to 88 ways of connecting three sources. One input can use the
  preceding bit or a verified recurrent update. The histories occupy the
  existing Softwell page. Training rows and programs live in chat memory.
- All eight combinations need at least two examples each and a strict
  majority. Pi allows up to three training errors. It tries six input
  orders and keeps a program with the fewest conditional operations.
  Mind and the Pi interpreter must reproduce all eight fitted outputs.
- The program and three smaller predictors, each missing a different
  connection, freeze before validation. In each of two fresh blocks of
  16, the program must predict at least 13 outcomes correctly, beat each
  smaller predictor by more than 1/64 mean squared error and pass the
  existing shared, local and adaptive checks. Only additional questions
  count toward the requirement for more useful checks than false alarms.
- A weak block or three net false alarms within a block retire the circuit.
  The feedback journal reconstructs validation progress on restart and
  rollback. Delayed feedback changes memory but earns no score.

`Neuron evolution` lists the input order and learned tables. Read a
four-entry gate in order `00, 01, 10, 11`. A hidden gate takes the first two
inputs. The output gate combines its bit with the third input. For a
selector, the third input chooses which of the two tables to apply to the
first pair. The two levels give the estimated error probability in 1024ths.

The native chat tests reconstruct all 218 three-input Boolean functions
that depend on every input. This checks representation and compilation.
A separate test trains a stock circuit through ordinary chat, changes a
curve observation, and checks that only the request for verification
changes. Simulated quantities and known answers supply no feedback.

The following synthetic tests use independent input bits and 192 math
outcomes per stream. Each row covers seeds 4500–4549. A retired circuit
can be replaced during the same stream.

| Target error pattern | Ever promoted | Active at end | Had a retirement |
| --- | ---: | ---: | ---: |
| Odd number of errors across three sources | 48/50 | 47/50 | 1/50 |
| Third bit selects the first or second bit | 45/50 | 40/50 | 6/50 |
| Only the first two bits matter | 0/50 | 0/50 | 0/50 |
| Independent noise | 0/50 | 0/50 | 0/50 |

These are controlled prediction tests. They leave open how much extra
checking helps users complete real tasks. The wiring search is limited
to three sources and two possible output levels.

## Planning with discoveries

In a fresh profile, `Use pack to estimate parcels` assigns a unit to the
result of the bundled packing simulator. Pi saves the pattern in the same
cognition snapshot as its learned programs. The assignment supplies no
formula or examples. You can also name a pattern taught with `Example`.
If a name matches several patterns, specify it in full, as in
`Use pack @a crates with @b extras to estimate parcels`.

```
How many parcels from 11 crates and 7 extras?
Why?
Assume 2 labels per 1 parcels
Find the fewest crates from 1 to 20 for at least 240 labels
Why?
Remember that result
```

The first question triggers discovery if needed. In this example the model
gives 126 parcels. The goal holds extras fixed at seven and checks integer
settings in order. Ten crates yield 238 labels. Eleven yield 252, so Pi
returns eleven. Restart and try the following turns.

```
Recall labels
We have 10 crates
We have 7 extras
We expect 3 crates
Using our inventory, find the fewest crates from 1 to 20 for at least 120 parcels
They just arrived
Using our inventory, find the fewest crates from 1 to 20 for at least 120 parcels
Why?
```

The first search stops at ten crates. The second can use eleven of the
thirteen on hand. Neither search spends inventory. Personal and group
counts stay separate. A saved note describes a past result. A new estimate
rechecks the observations, source versions and dependencies of the program.

- The planner accepts two distinct named inputs with whole nonnegative
  counts and a distinct output unit. Outputs may feed another program or
  an ordinary conversion. The user supplies the units and their meanings.
- Each turn shares up to eight simulated pair readings across missing
  programs. A matching answer or example can resume a pending plan.
  The managed launcher saves the request and its experiment together.
- Pi checks up to 512 integer settings against one verified snapshot.
  The discovery evaluator and Mind must agree. An unresolved smaller
  setting blocks a minimum. Predictions never enter the example journal.
- `Learned quantities` shows assignments and verification status.
  `Forget estimate parcels` removes just that assignment. A solver rollback
  can leave a name awaiting verification. A profile rollback restores the
  assignments, evidence, plans and inventory together.

## Transferring a repeating coordinate

In a fresh profile, teach Pi seven observations and ask it to predict a
new setting. These observations alone leave the rule unresolved.

```
Example: sort 0 crates with 0 shifts => 42
Example: sort 1 crates with 0 shifts => 9
Example: sort 2 crates with 0 shifts => 12
Example: sort 3 crates with 0 shifts => 25
Example: sort 4 crates with 0 shifts => 6
Example: sort 1 crates with 3 shifts => 12
Example: sort 3 crates with 4 shifts => 9
sort 11 crates with 7 shifts
```

Teach a second task with a different output at every position.

```
Example: rotate 0 trays with 0 steps => 17
Example: rotate 1 trays with 0 steps => 4
Example: rotate 2 trays with 0 steps => 13
Example: rotate 3 trays with 0 steps => 8
Example: rotate 4 trays with 0 steps => 21
Example: rotate 0 trays with 1 steps => 13
Example: rotate 1 trays with 1 steps => 8
Example: rotate 2 trays with 1 steps => 21
Example: rotate 3 trays with 1 steps => 17
Example: rotate 4 trays with 1 steps => 4
Example: rotate 4 trays with 4 steps => 13
Example: rotate 6 trays with 2 steps => 17
rotate 11 trays with 7 steps
```

Pi predicts 17. Try the first question again, even after restarting Pi.

```
sort 11 crates with 7 shifts
Why?
Learned operations
Imagine: sort 11 crates with 7 shifts | set @position = 3
Use sort to estimate parcels
We have 10 crates
We have 3 shifts
Using our inventory, find the fewest crates from 1 to 20 for at least 40 parcels
```

Both tasks use position `(@a + 2 * @b) mod 5`. At position zero, the tray
lesson returns 17 and the crate lesson returns 42. Setting position three
in imagination returns 25 without changing either lesson. The inventory
search finds that four crates yield 42 parcels with three shifts.

The [coordinate learner](src/pi/cycles.pi) tests `(u*a + v*b) mod p`
for periods 2 through 8. One coefficient is 1 and the other ranges from
1 to p−1. It skips equivalent relabelings. The number of distinct training
answers supplies the initial period. Each position needs two distinct input
pairs, and changing each input while holding the other fixed must change
the answer in at least one case. A transfer needs one training pair per
position and fits its own table. Both reserve two additional examples for
validation. Constant tables and tables with a shorter period are rejected.

If a second verified coordinate also explains the transfer, Pi suspends
the dependent operation and can ask for a distinguishing reading. A
correction such as `Example: rotate 1 trays with 1 steps => 0` withdraws
both operations. Chat, nightly learning and both memory backends recheck
the same source evidence.

## Learning a sequence of operations

In a fresh `./pi` profile, teach a weight rule and a price rule. Then
give five invoices. The examples supply totals without specifying how
to connect the two rules.

```
Example: weigh 0 beams with 0 struts => 7
Example: weigh 1 beams with 0 struts => 10
Example: weigh 0 beams with 1 struts => 8
Example: weigh 1 beams with 1 struts => 13
Example: weigh 2 beams with 0 struts => 19
Example: weigh 0 beams with 2 struts => 9
Example: weigh 4 beams with 3 struts => 82
Example: weigh 3 beams with 5 struts => 69
weigh 5 beams with 4 struts
Example: rate 0 grams with 0 struts => 11
Example: rate 1 grams with 0 struts => 12
Example: rate 0 grams with 1 struts => 14
Example: rate 1 grams with 1 struts => 17
Example: rate 2 grams with 0 struts => 15
Example: rate 0 grams with 2 struts => 17
Example: rate 4 grams with 3 struts => 60
Example: rate 3 grams with 5 struts => 65
rate 8 grams with 7 struts
Example: invoice 1 beams with 2 struts => 337
Example: invoice 2 beams with 3 struts => 1380
Example: invoice 3 beams with 1 struts => 1777
Example: invoice 4 beams with 3 struts => 7236
Example: invoice 1 beams with 5 struts => 901
invoice 5 beams with 4 struts
Why?
Imagine: invoice 5 beams with 4 struts | set weigh = 12
```

Pi predicts **16,907**. It passes the weight of 126 into the first
input of the rate rule and keeps the four struts as the second input.
Setting the weight to 12 in simulation gives 263. Restart and try this
inventory question using the newly learned operation.

```
Use invoice to estimate credits
We have 8 beams
We have 4 struts
Using our inventory, find the fewest beams from 1 to 8 for at least 16000 credits
Why?
```

The smallest setting is five beams. Correcting a source observation
withdraws the invoice and any operations that rely on it. If a later
lesson introduces a competing sequence, Pi can request a reading
that distinguishes the two.

The [sequence search](src/pi/sequences.pi) tries both orders of two
distinct named operations. For each order, it tries both arrangements
of the first inputs, either destination slot for the result, and either
original input for the remaining slot. Each mapping costs one candidate
from the shared 8,192 limit. Pi searches shallow calls first and must
finish comparing all candidates at a depth before choosing. The
intermediate value must affect a training prediction. The final two
observations are reserved for validation.

Pi compiles the chosen sequence into a Mind expression of at most
512 nodes and depth 16. The saved recipe keeps the argument order and
source names so Pi can reconstruct it and check the live evidence.
The [transfer test](tools/test_learning_procedures.py) varies the two
source formulas across 12 pairs and checks three new inputs per pair
in each destination slot. These 72 cases test a specific family of
numeric tasks. Transfer to other kinds of tasks remains open.

## Evidence and bounds

The learner accepts two nonnegative integer inputs through existing example
phrasing. It searches addition, subtraction, multiplication, small constants,
composition with retained bodies, and generated comparison/conditional trees.
Limits: 128 distinct examples per task, 32 retained programs, eight replay
guards, and 16 candidate explanations. Failed search abstains.
The inverse extension can derive a new integer constant instead of requiring
it to occur in the original small constant set. A discovery request has a
shared cap of 8192 candidates across forward search, inverse search,
numeric fitting and operation composition. An incomplete tier abstains.
Nightly reuse admits at most 32 supported bodies to the candidate pool, with
bounded depth and size; cyclic and unsupported words are ignored.

At least five examples are required. Selection reserves the last two.
The [numeric fitter](src/pi/dimensions.pi) first tries an integer slope and
intercept. It can split on either input, their sum, difference or product.
A new boundary requires adjacent training values, three distinct inputs per
side and a reserved observation on each side. Pi can extend the reserved
suffix to cover both sides. A verified boundary from another task lowers
the training requirement to two distinct inputs per side. A correction that
invalidates the source also withdraws dependent interpretations in chat,
nightly import and memory restore.

The [operation learner](src/pi/learnedfeatures.pi) tries verified operation
outputs singly, in sums, differences or products, and as inputs to threshold
tests. Each composition needs new observations for its own parameters and
validation. If reuse fails, Pi generates polynomial terms and solves for
integer coefficients with exact elimination. A quadratic needs six
independent training rows and a cubic needs ten. Both reserve two more
rows. Each operation fit, generated polynomial term or candidate coordinate
uses one unit of the search budget. `Learned operations` shows the current formulas.
Pi rebuilds dependency order from names on every load. Polynomials and repeating coordinates
start at level zero. Pi rechecks each transferred coordinate against its
original source before resolving calls. A composition or threshold is one level above its deepest
source, up to level four and the existing expression depth of 16. Missing
sources and circular calls prevent dependent programs from executing.

Validation participates in selection: it is not an untouched final benchmark.
Mind's existing independent `verify` checks the compiled trees. The external
integration tests supply new final inputs only after training.

Cached programs are checked against current observations; contradictions
invalidate reuse. Simulated answers never become labels. Complete-record
journal delimiters protect against truncated appends. Replay admission counts
actual candidate attempts on retained tasks, not wall time or fresh-task
learning. Novel tasks retain competing explanations regardless of replay
policy. Rollback affects the replay procedure, not all Pi architecture.
Instrument observations include a SHA-256 fingerprint of the measured table.
Changing or removing the table invalidates those observations on the next
read, so a saved rule cannot silently retain stale instrument evidence.

```
./build.sh examples/native/chat.pi out/chat
python3 tools/test_cognition.py out/chat
python3 tools/test_neuron_evolution.py out/chat
out/pic examples/native/discoverynight.pi out/discoverynight
python3 tools/test_discovery_night.py out/chat out/discoverynight
```

The cognition integration tests cover compound discovery and reuse;
generated context and invalidation; retained-program composition; saved
questions; real-answer resumption; two replay generations, retention and
rollback; truncated checkpoints; contradictory observations; and routing
answers to the correct pending lesson. They also check
explanations, simulation separation, shared feedback and reporting.
They also cover autonomous instrument learning, contradictions shared with flat
calculations, source changes, ambiguous
bindings, reading budgets, manual reads, and rejection of cyclic words.
The nightly tests exercise the actual gate and registry, alias deduplication,
counterexample withdrawal, the normal practice curriculum, and a new-task
vocabulary ablation after restart. Test drivers require an isolated profile
marker and never provide synthetic admission certificates.
The Linux full suite includes them. Windows runtime is not locally verified.

The current focused runs include 15 cognition, seven learning-procedure,
five nightly integration, and nine verified-memory tests. The normal practice curriculum admitted one word from three distinct
chat-discovered programs, with three probe records. The controlled gate test
admitted a reusable `(head + last) * last` operation. A fresh task requiring
`(a+b)*b+a` fails with that vocabulary removed and succeeds with it restored,
including a new input after restart. A separate run of the native `mind`
entry point used by `Sleep`, with an active profile and a one-night genome,
also admitted that operation and saved all three chat episodes.

Local validation on December 11, 2026: `./test.sh` passed the compiler
fixpoint, all 64 golden programs, the existing native dialogue integration,
15 cognition tests, seven learning-procedure tests, five nightly integration
tests, nine verified-memory tests, eight neuron tests, and seven representation tests: 51 focused tests
in total. The suite reported the pre-existing compiler
seeds as stale; they were not reseeded. Windows execution was not verified.

## Generated learning procedures

`src/pi/learningprocedures.pi` runs automatically after an ordinary discovery
is verified. It extracts arithmetic traces from that program, then searches
small expression trees for routines that recover one operand from the result
and the other operand. These derived traces are mathematical experiments;
they never enter the observation journal. No answer program is copied into
an inverse routine.

Proposals pass Pi-in-Pi verification on separate identities, including negative
values and zero. The producer cannot use those check samples. The search
scaffold then executes admitted bodies through Mind to infer an unknown
integer parameter from new training examples. Division by zero and
nonintegral inverses abstain. The resulting answer program still has to fit
all current observations and pass the existing independent verifier.

Promotion uses six task families outside the traces used to propose the
routine. Each trial changes their constants. Baseline and candidate have the
same 8192-candidate limit per task and the same primitive pool, without the
profile's saved answer programs or nightly vocabulary. The learner sees six
training examples; separate final inputs determine whether a task was solved.
These final inputs participate in promotion, so they are **selection data**.
The gate requires a strict gain in solved tasks, no lost task, and successful
rechecks of retained programs. Candidate count is not wall time or total
instruction cost; this is not a demonstrated compute-efficiency result.

Observed promotion sequence from the ordinary packing and shipping examples:

| Generation | Generated inverse body | Selection successes before → after | Candidates before → after, summed over six tasks |
| --- | --- | --- | --- |
| 1 | result divided by sibling | 0 → 3 | 12000 → 15744 |
| 2 | result minus sibling | 3 → 6 | 15744 → 14880 |

Each row is its own trial; parameters change between trials. After freezing
the resulting routines, external tests supply three nested families absent
from the promotion curriculum: `19*a+b`, `(a+23)*b`, and `31*b+a`. They verify
new inputs after restart. The first-generation solver cannot solve the first
family under the same search design; the second can. A separate test composes
inverse search with a retained conditional program. This is evidence of
transfer within a small arithmetic grammar, not unrestricted algorithm invention.

After learning the packing example above, teach the shipping examples to
obtain the second generation:

```
Example: ship 2 pallets with 3 bundles => 17
Example: ship 3 pallets with 4 bundles => 31
Example: ship 4 pallets with 2 bundles => 16
Example: ship 5 pallets with 3 bundles => 29
Example: ship 6 pallets with 4 bundles => 46
Example: ship 7 pallets with 2 bundles => 25
ship 11 pallets with 7 bundles?
Search procedures
What did you learn?
```

`Search procedures` shows the generated bodies, and `Cognition status` reports
the solver generation separately from the older replay generation.
`Rollback search` restores the previous solver, discovery library, replay
procedure and replay history. It clears the pending discovery and
in-memory prediction. Observations remain available. Rejected and rolled-back
proposals remain recorded so the same generation is not immediately promoted
again. This rollback does not rewind unrelated profile changes or the native
nightly/Softwell stores. `Rollback cognition` retains its existing narrower
meaning of restoring the replay procedure.

Focused validation:

```
out/pic examples/native/chat.pi out/chat
out/pic examples/native/procedurecheck.pi out/procedurecheck
python3 tools/test_learning_procedures.py out/chat out/procedurecheck
```

The tests cover eight successive generations, fixed budgets, incorrect inverse
rejection, independent final families, retained conditional composition,
singular initial examples, contradictory evidence, restart, rollback, and
separation of mathematical experiments from observations.

### Learning two coefficients from two rows

Continue in the same profile after the packing and shipping lessons above.

```
Example: price 2 parts with 3 fees => 41
Example: price 3 parts with 4 fees => 61
Example: price 4 parts with 2 fees => 78
Example: price 5 parts with 3 fees => 98
Example: price 6 parts with 4 fees => 118
Example: price 7 parts with 2 fees => 135
price 11 parts with 7 fees
Example: fill 2 bins with 3 layers => 75
Example: fill 3 bins with 4 layers => 104
Example: fill 4 bins with 2 layers => 54
Example: fill 5 bins with 3 layers => 84
Example: fill 6 bins with 4 layers => 116
Example: fill 7 bins with 2 layers => 60
fill 11 bins with 7 layers
Search procedures
```

Pi learns `19*a+b` and `(a+23)*b`. For each verified arithmetic program
with one inferred constant, Pi temporarily substitutes zero and one.
The difference between those evaluations gives the part scaled by the
constant. The zero evaluation gives the remaining part. Only training
examples supply these traces. The substitutions never enter the journal.

Pi searches for an expression to combine two columns of values, using its
earlier inverse routine to divide exactly. With these lessons it finds the
two-variable form of Cramer's rule after 1,078 candidates. Swapping the
columns recovers the second coefficient. The native evaluator and independent
interpreter check signed examples. The procedure must abstain on singular
systems and nonintegral coefficients.

The third generation solved nine of nine selection tasks, up from six under
the same 8,192-candidate limit per task. Total candidate checks across the
nine tasks rose from 26,070 to 26,406. Cost on the six earlier successes
stayed the same. The gate checks both retention and solved tasks per
candidate. The selection tasks are separate from the following example.

```
Example: tally 2 beams with 3 struts => 1
Example: tally 3 beams with 4 struts => 7
Example: tally 4 beams with 2 struts => 46
Example: tally 5 beams with 3 struts => 52
Example: tally 6 beams with 4 struts => 58
Example: tally 7 beams with 2 struts => 97
tally 11 beams with 7 struts
Why?
```

Pi predicts 110 from `17*a-11*b`. The explanation identifies the two
training rows. The final two examples remain reserved for checking.
The new search runs after the existing solvers, using the remaining budget.
It considers pairs of monomials through degree three and up to six verified
conditional programs. When predictions disagree, ordinary chat asks for a
distinguishing observation or uses a matching local instrument.

### Learning new solver connections

Continue after the tally lesson. These examples require three coefficients.

```
Example: charge 2 beams with 3 struts => 4
Example: charge 3 beams with 4 struts => -2
Example: charge 4 beams with 2 struts => 31
Example: charge 5 beams with 3 struts => 25
Example: charge 6 beams with 4 struts => 19
Example: charge 7 beams with 2 struts => 52
charge 11 beams with 7 struts
Why?
```

The two-row solver cannot fit this rule. Pi replays the verified tally
lesson to recover its coefficients, then privately adds a feature with a
known weight. It tries 24 input permutations for each choice of pivot
feature. Among successful arrangements it prefers smaller intermediate
numbers. The selected layer reduces three columns to two, calls the earlier
solver and recovers the remaining coefficient with the generated inverse
routines. The charge prediction is 15 from `7*a - 13*b + 29`.

Now the verified charge lesson can teach the next generation.

```
Example: grade 2 beams with 3 struts => 52
Example: grade 3 beams with 4 struts => 73
Example: grade 4 beams with 2 struts => 127
Example: grade 5 beams with 3 struts => 175
Example: grade 6 beams with 4 struts => 229
Example: grade 7 beams with 2 struts => 361
Example: grade 3 beams with 7 struts => 61
grade 11 beams with 7 struts
Why?
Search procedures
```

Pi predicts 677 from `8*a*a - 5*a*b + 11*b + 17`. The four-row solver
calls the three-row solver, which still calls the two-row solver. Each
layer must solve the triggering task before promotion. Proposals and
feature subsets share the remaining 8,192-candidate request budget.
Separate selection runs use an empty library and fresh coefficients.

| Generation | Connections tried | Selection tasks solved | Total candidates across selection tasks |
| --- | ---: | ---: | ---: |
| 4 | 72 | 9 to 11 of 11 | 32,836 to 33,076 |
| 5 | 96 | 11 to 13 of 13 | 39,829 to 40,249 |

Each row compares both versions on the same tasks. The gate requires
strictly more solved tasks per candidate and no extra candidates on
previous successes. These counts measure search work. They exclude
wall time and the cost of running the promotion tests themselves.

The extra layers fit three or four nonzero integer coefficients over
two inputs and monomials through degree three. They need at least one
extra training example beyond the number of coefficients and two
reserved examples. A preview with `Compare models` cannot promote a
layer. Each `Rollback search` restores the previous connections and
discovery library while retaining observations. `Rollback Pi` restores
the whole managed checkpoint, including observations.

### Learning two competing rates

Suppose you always see the cheaper of two quotes without knowing which
supplier won. The [chat example](docs/chat.md#learning-two-competing-rates)
shows how Pi recovers both formulas. An earlier verified two-row lesson
supplies the teaching material. Either before or after adding the extra
solver connections, an unsolved question can trigger this search.

1. Pi recovers the coefficients of the earlier lesson from its training
   rows. It privately perturbs those coefficients to create a second
   rate and mixes their answers into lower and upper quote exercises.
2. The [native generator](src/pi/competingrates.pi) tries small decision
   trees. A successful tree groups the outcomes that one rate fails to
   explain, allowing the two-row solver to recover the other rate. It
   must also choose the right result on both exercises. The example takes
   19 attempts. Separate checks cover signed inputs, zero and ties.
3. Pi tries pairs from `1, a, b, a², ab, b²`. For each pair it takes
   three training rows with distinct feature ratios. At least two come
   from the same rate. A tie can belong to either. Pi tries all three
   possible pairs of rows as starting points. That costs at most 45
   candidate fits. Synthesis and fitting share the remaining 8,192
   candidate budget with earlier searches.
4. Each rate needs three distinct ratios where it wins outright. Ties
   and repetitions at a different scale cannot supply that support.
   The last two observations stay out of fitting. Pi embeds the generated
   decision tree in the answer program and verifies it against all rows.
   If a polynomial also fits during a new comparison, Pi can request a
   reading that distinguishes the programs.

In the six-generation test, the previous solver solved 13 of 15 selection
tasks in 47,527 candidate checks. The proposed solver solved all 15 in
46,957 checks and used the same number of checks on each earlier success.
These figures count candidates and exclude the cost of the promotion
tests. They do not establish a wall-clock speedup.

The [transfer test](tools/test_learning_procedures.py) freezes the
procedure and gives each task a separate copy of the profile. It tests
all 15 feature pairs with both selection directions. Each task gets eight
examples and can request one distinguishing observation. All 210 final
predictions on seven fresh input pairs per task matched the reference
calculations. The earlier two-row solver and the fixed search strategy
remain essential to this result.

### Learning from a previous solver

The [recursive rate solvers](src/pi/recursiverates.pi) use the same
two features as the two-rate procedure. Pi can learn a third rate by
fitting one rate and giving the remaining observations to the two-rate
solver. Once Pi has verified a three-rate lesson, it can repeat the
process to learn a fourth. The [chat guide](docs/chat.md#learning-from-a-previous-solver)
has a runnable example.

For nonnegative features `u` and `v`, each winning rate occupies an
interval of `u/v`. Pi orders two rows by comparing cross products so
that a zero denominator is safe. The two extreme distinct ratios on
one end identify a rate. All rates must win outright at three distinct
ratios each. Pi rechecks that condition against every competitor before
accepting the fit. Ties and scaled copies cannot supply missing support.
The last two answers stay reserved for validation, giving minimum lesson
sizes of 11 and 14 observations respectively.

An unsolved question can trigger one proposed upgrade. Pi replays a
verified lesson from the current solver using only its training rows.
In private exercises it moves those ratios inside a narrower interval
and adds a rate that wins outside it. It also reverses the row order
and negates the outcomes to switch the winning direction. These exercises
never enter the journal.

Pi tries 24 input orders for the previous arithmetic expression and six
ways of routing the decision codes. It favors verified connections that
pass fewer rows to the earlier solvers. A separate interpreter checks the
ordering on proportional rows, zero coordinates and large products.
Synthesis costs 144 candidates. Fitting reserves up to 60 candidates for
the three-rate solver and 75 for the four-rate solver within the same
8,192-candidate request limit. An incomplete search cannot promote a link.

With the four-coefficient and two-rate procedures already installed,
the [integration test](tools/test_learning_procedures.py) reaches these
two further generations.

| Generation | Earlier lesson | Selection tasks solved | Total candidate budget used |
| --- | --- | ---: | ---: |
| 7 | Two competing quotes | 15 to 17 of 17 | 54,803 to 54,263 |
| 8 | Three freight rates | 17 to 19 of 19 | 62,612 to 62,102 |

Each comparison uses the same tasks on both sides. Previously solved
tasks keep their candidate counts. These counts measure search budgets,
and exclude the work of running the selection trials themselves.

The transfer test gives both frozen generations the same examples and
questions in separate profiles. It covers six feature pairs, both
selection directions and two rate counts. On all 24 new tasks, the
immediate predecessor declined the first question. The upgraded solver
answered all seven fresh questions per task correctly, including six
after restart. Two successive rollbacks restore the earlier programs
and keep the recorded examples.

## From a learned quantity to an action plan

The [meter and lift exercise](docs/chat.md#choosing-actions-by-estimated-cost)
connects numeric learning to a separate binary control problem. The
meter knows nothing about the lift. The lift reports only whether a
sequence from reset reached the goal. A user supplies the settings
that each control would use and the unit to minimize.

[The planner](src/pi/actioncosts.pi) resolves a phrase through the existing
effect catalog or takes an explicit binary goal. It retrieves the named
quantity through `qty_network`, which rechecks the current observation
journal and dependencies. Each control must pass `qty_compute`, including
agreement with the Mind evaluator and any competing interpretations.
A missing rule can start ordinary numeric discovery. Predictions about
action costs never become training examples.

Pi orders every sequence within the horizon by summed cost, length
and control order. It tests them from reset until a sequence reaches
the goal. It keeps histories with identical readings separate, since
the same next input can distinguish them. Every earlier sequence must
have a recorded contrary outcome. A missing observation, conflicting
source or exhausted probe budget blocks a minimum claim.

The ordinary planner and cost search share bench readings keyed to the
exact device definition and calibrated channel. The managed checkpoint
keeps the goal and input settings. On continuation Pi rebuilds the
ranking from the live rule and readings. Imagined comparisons use
only saved evidence. They cannot move a paused search forward.

The [native chat tests](tools/test_cognition.py) compare the lift result
against exhaustive enumeration for 36 settings. They also change the
bench, invalidate a meter and withdraw an upstream rule from a composed
price. The [transfer test](tools/test_learning_procedures.py) uses the
three-rate and four-rate lessons on 48 fresh five-state devices. All
96 decisions and their read-only replays matched exhaustive search.
Fourteen decisions cost less than the first shortest solution. Four of
those used extra actions. A [checkpoint test](tools/test_profile_checkpoint.py)
requires 40 outcomes, recovers the first 32 after rollback and completes
the plan with eight more.

The measurements establish the effect of each tested sequence in the
simulator. Cost optimality is conditional on the assigned rule, fixed
control settings, additivity and search horizon. With the sequence
meter below, the estimated charge can also depend on past controls.

## Learning a representation of action history

The [sequence meter](docs/chat.md#learning-costs-from-action-history)
reports one total for a control sequence from reset. The [experiment
driver](src/pi/costresearch.pi) measures each control alone. The
[program generator](src/pi/costprograms.pi) then tries to predict
whole totals by adding a generated charge at each step. A charge can
depend on the current isolated reading and the history of earlier ones.

Pi builds arithmetic expressions from the reading, one, addition,
subtraction, multiplication, minimum and maximum. It can also generate
a fold over earlier readings. The fold starts at zero. Its update is
another generated expression that can use the previous state. For the
cargo lift, the update keeps the larger of the state and the earlier
reading. Other devices need a sum, a count or the last reading. The
meter supplies none of those features.

Search proceeds by expression cost. An arithmetic operation costs one,
a fold costs one and each operation repeated inside a fold costs two.
Pi compares complete groups of equal cost within 8,192 proposals.
For each control prefix it caches the child expressions' values.
Expressions with identical vectors on all available prefixes share one
representative. This is a finite comparison. They can disagree elsewhere.

After each measurement Pi keeps the simplest surviving programs.
When several remain, it picks the next input that minimizes the largest
group that could survive. Ties favor new prefixes. After three readings
of longer sequences, a sole survivor must predict two more unused
readings. Pi reconstructs every observed total and checks the generated
steps with Mind and its separate Pi interpreter. A later counterexample
withdraws the program and restarts search with the new evidence.

A stalled search can use up to three verified programs from other
devices as additional atoms within the remaining budget. A successful
transfer stores the expanded expression, limited to a cost of 24.
It must pass the target device's own checks. The pump example initially
exhausts the search budget. With the lift program F and isolated reading
x, Pi constructs F + (F − x). This doubles the contribution of the
remembered peak. The [checkpoint test](tools/test_profile_checkpoint.py)
shows how a night can reopen that problem and how rollback undoes it.

### Independent cost benchmark before adaptive memory

[Run the evaluator](tools/benchmark_costs.py) from the checkout with
a locally built compiler. Omit the seed to generate a new run.

```sh
out/pic examples/native/chat.pi out/chat
out/pic examples/native/procedurecheck.pi out/procedurecheck
python3 tools/benchmark_costs.py out/chat out/procedurecheck --rounds 4 --seed 4253098879
```

The Python evaluator implements ten billing rules independently. It
generates four devices per rule, with randomized isolated readings and
44 available traces of lengths one to four. Each device gets a fresh
profile in each arm. Only the transfer arm first studies the bundled lift.
After both native learners exit, the evaluator freezes their records and
generates ten hidden questions per device, five each of lengths five
and six. It scores read-only predictions after restart and checks the
records stayed byte-identical. The repository's locked test is separate.

| Method | Correct | Incorrect | Declined | All ten correct |
| --- | ---: | ---: | ---: | ---: |
| Sum of isolated readings | 42 | 358 | 0 | 4/40 devices |
| Generated programs from scratch | 280 | 0 | 120 | 28/40 devices |
| Generated programs with the lift lesson | 320 | 0 | 80 | 32/40 devices |

The first learned arm used 276 readings across 40 devices. Disabling
history led to admission on just the four fixed-price devices. Transfer
added all four devices charging twice the earlier peak. Both learned
arms declined all switch-fee and two-step-delay questions. The supplied
operators, reset convention and measured settings constrain what Pi can
discover. The benchmark covers synthetic devices with known families.
It does not establish general intelligence or correctness on new families.

The optimized and reference searches produced identical programs, readings,
predictions and decisions on all 40 paired replays. The reference recomputes
each expression and rescans each prefix. On the local Linux run, median
process times were 255.58 ms optimized and 446.66 ms reference. The median
of the 40 individual speed ratios was 1.65×. Timing includes process startup
and verification, alternates execution order and excludes the separate
transfer arm. Results depend on the host.

### Adaptive memory and scheduling

[Memory search](src/pi/lagsearch.pi) starts with 15 one-term plans.
At each distance from one to five, try the prior reading, an equality
indicator and a difference indicator. Subtract the sum of isolated
readings from each observed total and fit the residuals by exact integer
elimination. Require full rank, nonzero integral weights, agreement on
every observed total and nonnegative step charges within the meter limit.
Three-term pivot rows are limited to magnitudes of 10,000 before elimination.
A fitted program compiles to existing Mind operations for verification.

The initial fallback runs when ordinary enumeration cannot complete
another tier. A verified memory program changes the next search.
After the isolated readings fail to explain a sequence, Pi tries the
previous feature combinations and generates children by adding one
new term. It discards the old weights and fits all coefficients again.
Up to three memory programs and three ordinary programs can contribute.
Each attempted feature combination counts against the 8,192-expression
budget, including retries. Each study still gets at most 12 measurements.
These bounds count proposals and readings, not machine instructions.

When possible, a proposed memory rule faces a short trace just before
the longest delay can contribute. A counterexample can resolve a formerly
underdetermined system. Pi refits on the expanded evidence and falls back
to ordinary enumeration when the shortcut fails. Two fresh checks are
required before a rule can guide a schedule or teach another search.
Withdrawal removes it from future searches. Already verified descendants
have their own measurements and remain independent of the teacher.

[Run the example](docs/chat.md#scheduling-jobs-with-learned-memory) to
see energy measurements inform a search for job durations. On the bundled
workshop, the target study tried 44 candidates with the two earlier
lessons. For five local Linux process runs per condition, the median
workshop study took 16.3 ms with 11,520 KiB peak resident memory after
the lessons. Starting fresh, the unsuccessful search took 515.3 ms
and 101,240 KiB. These medians exclude learning the earlier tasks and
include startup. The two searches had different outcomes.

Reproduce the evaluations using the binaries built above.

```sh
python3 tools/benchmark_costs.py out/chat out/procedurecheck --seed 4253098879
python3 tools/benchmark_costs.py out/chat out/procedurecheck --seed 985073116
python3 tools/benchmark_schedules.py out/chat --seed 1788326900
python3 tools/benchmark_schedules.py out/chat --novel --seed 994767131
```

The original cost batches are regression tests. The first exposed an
incorrect delay rule that matched five long sequences. A shorter probe
rejected it. On the two original batches combined, starting fresh produced
720 correct predictions and 80 abstentions. With the prior lift lesson,
all 800 were correct, up from 640. Neither final run had an incorrect
prediction. These results describe the two known seeds.

The [schedule evaluator](tools/benchmark_schedules.py)
generates measurements for sequences of up to four jobs and freezes each
target before drawing five-job requests. Python prices every permutation
independently. The second batch changes the delay from two to three and
the repetition distance from two to one.

| Target across both schedule batches | Prior studies | Correct durations | Optimal orders | Declined |
| --- | --- | ---: | ---: | ---: |
| Bindery | None | 0 | 0 | 80 |
| Bindery | Motor | 80 | 80 | 0 |
| Workshop | None | 0 | 0 | 80 |
| Workshop | Motor | 0 | 0 | 80 |
| Workshop | Motor and bindery | 80 | 80 | 0 |

The synthetic tasks share a sequence model. Transfer here means extending
a successful feature set and choosing when to search it. The feature
operators, elimination algorithm and admission policy remain fixed.
There is no unrestricted self-modification or third-party certification.

### Synthesizing measurement operators

[Run the example](docs/chat.md#learning-a-measurement-operator) to see
Pi distinguish controls that have the same isolated reading. The previous
learner could only see the list of prices. In the loom example, two lists
of five tens correspond to 58 and 42 joules. The old search declined the
task. The new learner can use control identity after a conflicting pair of
measurements, or on an explicit request to study transitions.

The [synthesizer](src/pi/edgeoperators.pi) receives control names, the
available settings, the names of previously measured settings and up to
eight verified procedures. It cannot see the meter values. It uses a
supplied model with an initial charge and a separate charge for each
ordered pair of consecutive controls. It must generate both the list
of experiments to perform and the arithmetic for turning their readings
into a table of charges.

For two slots a and b, each experiment contributes a count for the
initial control and counts for aa, ab, ba and bb. Pi enumerates sums of
up to fifteen available patterns of one to nine steps. It groups sums that
agree on all counts except ab. Subtracting two members cancels those
other charges. The difference in ab counts supplies the divisor. Slots
must work for all ordered pairs, including the same control twice.
Repeated terms use the same reading. Search charges each sum and each
comparison, completing the tier before choosing a procedure that needs
the fewest distinct measurements.

A transferred procedure first attempts direct reuse. When a setting
is missing, Pi can insert or delete a symbol at a shared position across
same-length patterns and add up to two copies of existing terms on each
side. It computes the new divisor from the edited expression. Each
teacher gets up to 256 proposals for edits and comparisons within the
shared cap. A failed transfer leaves the remaining budget for ordinary
synthesis. A verified child can teach subsequent searches.

| Example | Required probe | From scratch | With earlier examples |
| --- | --- | ---: | ---: |
| Loom | abb | 84 | First lesson |
| Dryer | abbb | 462 | 58 |
| Furnace | abbbb | 1,716 | 76 |

These are proposal counts for the [example conversation](examples/learn-transitions.in).
They exclude the cost of learning the teachers. Different proposal types
can require different computation.

**Verification.** A separate simulator tests the generated numerator on
six unit vectors before division. These span the two initial and four
transition prices. The identity holds by linearity within this model.
Pi also compiles the arithmetic to Mind, checks the interpreter against
the synthetic cases and checks the fitted table against native execution.
A negative, fractional or out-of-range charge rejects the fit.

A model must reproduce every recorded total and predict two fresh
measurements without using either for fitting. Before use, Pi reconstructs
the table from the saved operator and training readings. The earlier
teacher can then be removed. A later contradiction withdraws the local
table from planning and future teaching. Checkpoints preserve unfinished
measurements and verified procedures. No simulated calibration data
enters the observation journal.

**Evaluation.** Build chat and procedurecheck as above, then run the
[separate Python evaluator](tools/benchmark_transitions.py).

```sh
python3 tools/benchmark_transitions.py out/chat out/procedurecheck --rounds 8 --seed 2633312133
```

The evaluator randomizes prices across eight targets per setting pattern.
It trains on two separate tasks before creating each target. Both arms
have the same target proposal cap and 12-reading allowance. Success
requires all four directed charges to be exact.

| Available probes | Fresh, 128 | Transfer, 128 | Fresh, 8,192 | Transfer, 8,192 |
| --- | ---: | ---: | ---: | ---: |
| abb | 8 | 8 | 8 | 8 |
| abbb | 0 | 8 | 8 | 8 |
| abbbb | 0 | 8 | 8 | 8 |
| aabb | 0 | 0 | 8 | 8 |
| All five-step sequences | 0 | 0 | 0 | 8 |
| Closed walks only | 0 | 0 | 0 | 0 |
| **Complete tables out of 48** | **8** | **24** | **32** | **40** |

All other trials declined. The dense case is a deliberate stress test
of the complete-tier limit. For the closed walks, every trip from a to b
is matched by a return from b to a. The two charges cannot be identified
separately. The learner requires a complete table even for a query whose
total might be identifiable on its own.

After the production chat learner exited, the evaluator drew 20 unseen
sequences per target, including the four ordered pairs, and queried a
fresh process without changing its target journal. With prior lessons,
800 predictions matched, 160 were declined and none were incorrect.
These are synthetic tests with a fixed model and operator grammar.
They do not cover arbitrary history dependence or the locked benchmark.

### Learning a transition grammar

In the [weaver example](docs/chat.md#learning-a-transition-grammar),
Pi learns a way to edit a whole formula from a progression of shorter
ones. With the same teachers, a search limited to direct reuse, single
edits and enumeration exhausts 8,192 proposals. The learned rule reaches
the eight-step formula in ten proposals, including three applications.
It takes eight readings on the new instrument.

The [learner](src/pi/edgegrammar.pi) sorts the distinct probes on each
side of the subtraction and records their runs of identical symbols.
For example, `abbb` has shape `ab` and lengths 1 and 3. Pi collects
the divisor, each probe's multiplicity and its run lengths in a vector.
For two formulas with matching shapes and increasing maximum length,
Pi computes the integer change between vectors. Repeating that change
must reproduce the full vector for a third verified formula from another
device. A different valid solution on the third device can prevent
admission.

After trying direct reuse, Pi can apply this edit repeatedly until the
target supplies the necessary settings. Each step must increase the
maximum length, preserve the shape and pass the arithmetic verifier.
Pi never records readings for skipped steps. It fits the resulting
formula locally and reserves two fresh checks as above. If no rule
applies, ordinary edits and enumeration share what remains of the budget.
The search charges a proposal for each direct attempt, teaching pair,
replay comparison and rewrite application.

`Transition grammar` rebuilds the rules from current, reverified profile
records. A derived formula and its descendants can supply concrete
procedures, but are excluded from induction. Withdrawing a source or
restoring a checkpoint changes the available rules. A target with its
own verified evidence remains usable without its teachers.

**Matched comparison.** Run the [evaluator](tools/benchmark_grammar.py)
with the native executables built above.

```sh
python3 tools/benchmark_grammar.py out/chat out/procedurecheck --seed 3774444887
python3 tools/benchmark_grammar.py out/chat out/procedurecheck --seed 3774444887 --cap 128
```

The evaluator trains three devices before creating each target. It
varies the names, initial prices, directed charges, row order and
additional closed walks. Each row below covers four trials at each
of lengths seven, eight and nine. Both searches get the same lessons,
settings, nine-step probe limit, fifteen terms per side and twelve
readings. The `fixed` diagnostic disables only rule induction. A success
requires agreement on all four directed charges.

| Target pattern | Fixed, 128 | Learned, 128 | Fixed, 8,192 | Learned, 8,192 |
| --- | ---: | ---: | ---: | ---: |
| One a, increasing b run | 0 | 12 | 0 | 12 |
| Increasing a run, one b | 0 | 12 | 12 | 12 |
| Increasing a run, two b | 0 | 12 | 12 | 12 |
| Two a, increasing b run | 0 | 10 | 4 | 10 |
| Closed walks only | 0 | 0 | 0 | 0 |
| **Complete tables out of 60** | **0** | **46** | **28** | **46** |

The 14 declines with induction include 12 underdetermined targets
and two trials without a matching rule. One of those had an unfinished
lesson. After ordinary chat training at 8,192 proposals, a new process
answered 920 unseen questions correctly, declined 280 and returned no
wrong totals. Each target journal stayed unchanged during questioning.

The gain is in coverage at equal proposal counts. Median diagnostic
process time at 8,192 was about 68 ms with induction and 44 ms with the
fixed search on one Linux host. This includes rechecking teachers and
excludes training them. The synthetic families use adjacent charges
and regular edits. The next experiment compares search orders under a
shared time limit.

### Choosing a search order under a deadline

The [native selector](src/pi/edgestrategy.pi) learns when to build a
formula from scratch before trying learned rewrites. Try the
[chat example](docs/chat.md#tuning-transition-search) to train it on
the current machine. Tuning is optional. The default remains transfer
first.

Both searches reuse a matching formula immediately. Transfer then
tries rewrites and local edits before enumerating sums. Early enumeration
starts with sums. After at least 4,096 enumeration proposals it can pause
between sums to try transfer once, preserving the frontier and partial
groups. If transfer fails, enumeration resumes. All work shares the same
8,192 proposals. Both orders check that a rewrite chain leads to usable
settings before paying for each intermediate arithmetic proof.

An open probe must start and end on different controls and work for
every ordered pair. Closed walks balance arrivals and departures at
each control, so they cannot isolate a single directed charge. When
there is no usable open probe, both planners decline immediately.
Otherwise Pi finds the longest run of identical controls in each
eligible probe and takes the minimum. Long repetitions increase the
coefficient of a charge that the formula may need to cancel.

**Replay and admission.** Pi rechecks each saved lesson and the ordered
list of teachers available for its original study. It takes up to eight
eligible lessons in name order, requiring at least four with three or
more prior procedures each. Both search orders start from the same
settings and isolated control names. They receive no prices, meter
callback or target formula. The exercise is to return a verified
arithmetic identity with room for two independent checks.

Pi alternates execution order and takes each median over three runs.
A failed or late proof costs the full 100 ms. It compares constant
orders and both assignments at each midpoint between observed run
lengths, minimizing failures first and total charged time second.
It refits with each task omitted. Every held-out choice must agree
with the final rule and succeed. Each branch needs two examples.
The selections together must save at least 10% against each constant
order on replay. Saved timing evidence is bound to the lesson and
teacher tables and teacher programs. A missing or invalid source
restores the default. Checkpoints include the timing record.

**Evaluation.** The [independent driver](tools/benchmark_strategy.py)
creates new targets after tuning, varies prices and extra closed walks,
randomizes method order and checks the frozen training profile. The
sweep covers all 36 one-switch patterns of lengths two to nine, three
alternating patterns and four closed controls, twice each. Every method
gets the same target, teachers, twelve readings and formula deadline.
Success requires all four directed charges and both fresh checks.

```sh
python3 tools/benchmark_strategy.py out/chat out/procedurecheck --sweep --rounds 2 --seed 1836914662
```

| Limit | Order | Exact tables / 86 | Late | Other declines | Mean search | Mean process |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 50 ms | Transfer | 64 | 3 | 19 | 18.20 ms | 109.03 ms |
| 50 ms | Early enumeration | 63 | 3 | 20 | 16.01 ms | 105.29 ms |
| 50 ms | Tuned | 66 | 1 | 19 | 17.20 ms | 107.90 ms |
| 100 ms | Transfer | 66 | 0 | 20 | 18.81 ms | 113.49 ms |
| 100 ms | Early enumeration | 66 | 0 | 20 | 15.09 ms | 103.72 ms |
| 100 ms | Tuned | 66 | 0 | 20 | 16.75 ms | 105.13 ms |

In this Linux run, seven initial studies and tuning took 866 ms.
The four replay choices cost 46.3 ms in total versus 59.2 and 67.8 ms
for the fixed orders. Replay costs exclude fitting and loading the
selector. The new target timer includes loading and checking the
selector, search and arithmetic proof. It uses the native performance
counter and discards late results even when a check runs past the
deadline. Process time also includes startup, rechecking teachers,
acquiring readings and verifying the fitted table.

No method returned an incorrect table. The tuned order recovered two
more tables than transfer at 50 ms. Early enumeration had the lowest
mean time at both limits. The margin in coverage is small, timings
vary with host load, and the cases share the adjacent-charge model.
The replay threshold provides no guarantee of a speedup on new tasks.

### Evolving a transition search procedure

[Native generation](src/pi/edgeprograms.pi) starts with a variable probe.
It runs the current program on probes from independently verified
formulas. If an unwanted charge remains, that failure determines which
coordinate the next instruction can target. Pi tries inserting a
companion probe at each position. The available operations repeat a
control, swap the controls or reverse the probe. Integer elimination
determines the coefficients from the new settings. The generated
program contains no instrument names, stored prices or fixed weights.

The first successful edit is frozen before assessment. Pi compares it
with its parent on all 255 normalized open words of lengths two through
nine. Each word supplies its ordered substitutions and the two isolated
controls. A promotion must retain every earlier solution and add at
least two solutions outside the source lessons. The arithmetic check
covers every counted solution. Two new ones must additionally pass the
independent meter and Mind checks. This gate measures the generated
procedure alone. The complete planner still tries exact reuse first
and can fall back to the earlier searches. Every deployed proposal
requires the full proof and two fresh challenges on its target.

The [evaluation driver](tools/benchmark_generations.py) freezes each
profile before creating target instruments. It checks every reading,
the full price table, budgets and journal integrity. The probe shapes
are covered by the structural gate. Labels, prices, extra settings and
target observations are absent from synthesis and promotion.

```sh
python3 tools/benchmark_generations.py out/chat out/procedurecheck --ms 1000 --third
```

| Frozen profile | Original sweep, correct / 78 open | Multi-switch sweep, correct / 40 open |
| --- | ---: | ---: |
| Seven lessons and tuning | 66 | — |
| First generation | 66 | — |
| Second generation | 78 | 9 |
| Second generation plus an alternating lesson | — | 9 |
| Third generation with the same alternating lesson | — | 20 |

In this Linux run with seed 1836914662, each sweep also included eight
closed controls. Every planner declined those eight. No table was wrong
and neither successor lost a previously solved target in the paired
comparisons. The second generation recovered six previously missed
shapes at two price draws each. The third gained eleven cases over its
parent with identical lessons. Twenty open multi-switch cases still
went unsolved. These are tests of bounded procedure generation within
one adjacent-charge model. The editor, verifier, 15-term width limit
and 8,192-proposal ceiling are fixed.

### Learning to complete sparse tables

Pi can now learn an arithmetic procedure on unordered pairs of
categorical labels. A [table](examples/native/measurements/rentals.grid)
can contain rooms and time slots, for example. The [planner](src/pi/gridpaths.pi)
uses only the settings to build a spanning forest of the row and column
vertices. Each remaining cell can be tested from a path of tree cells.
No test supplies an input to another test.

The [first search](src/pi/gridmath.pi) enumerates 192 expressions over
three inputs, two tree shapes and four arithmetic operations. Each
input occurs once. Independent rational probes group equivalent
expressions. A candidate must reverse cleanly and cancel backtracking.
The [second search](src/pi/gridprograms.pi) tries 18 ways to insert
that learned expression into itself on five-cell paths. It retains the
original calculation on three cells and can repeat the new instruction
on seven or nine. Either search needs at least two fitting cases and two
reserved predictions. An incomplete sweep, disagreement or failed
prediction prevents publication. Native execution requires exact integer
division and a bounded result. Mind independently checks the expression.

An unshifted study fits no coefficients. It predicts every non-tree
reading before measuring any of them. [Chat](src/pi/gridresearch.pi) replays
lesson and study records against current source identities. Predictions
check all shortest paths within the limits of 256 paths and 8,192
partial proposals. Competing reversible rules that fit the component
and disagree on the requested value block the estimate.

The [independent benchmark](tools/benchmark_grids.py) generates devices
after training. It uses separate profiles for additive and multiplicative
effects. Each target has four missing values at distances 3, 5, 7 and 9
and two disconnected controls. The two lessons use a dense table and
six parallel three-edge paths. Three of the five target layouts differ
from both teaching layouts.

```sh
python3 tools/benchmark_grids.py out/chat --rounds 4 --seed 1836914662
python3 tools/benchmark_grids.py out/chat --rounds 5 --seed 785346059
```

| Run | Target grids | First generation correct | Second generation correct | Disconnected controls declined by generation two |
| --- | ---: | ---: | ---: | ---: |
| Four rounds | 40 | 8 of 160 | 160 of 160 | 80 of 80 |
| Five rounds | 50 | 10 of 200 | 200 of 200 | 100 of 100 |

There were no wrong estimates on these generated devices. These
results cover positive separable tables. The planner, arithmetic
grammar, reduction search and admission checks are supplied. The
expressions and their composition are learned. More general interactions
between rows and columns can violate both tested families.

### Learning across tables and schedules

`Research methods` runs a [native experiment](src/pi/methods.pi).
Pi groups readings by the two roles supplied by each file format.
For example, a panel height and width, or a worker and job, form one
edge. The learner receives paths of numbers without an arithmetic
family label. It has to infer which arithmetic, if any, fits each table.

- **Memory.** The [history](src/pi/gridresearch.pi) accepts the earlier
  version-one format and holds three distinct three-input programs, each
  with one optional refinement. A refinement calls its own verified
  parent. Failed replay isolates that branch. Studies retain their exact
  program across unrelated promotions.
- **Experiment design.** The [planner](src/pi/gridpaths.pi) searches up to
  eight combinations of root side, degree preference and traversal order
  using settings alone. It freezes the first forest with at least four
  exercises of one width. Every chord participates. The last two are
  checks. A failed check cannot trigger a new plan.
- **Synthesis.** The initial search tests 192 expressions. A three-cell
  calculation cannot handle longer paths on its own. Pi can now use
  five-, seven- or nine-cell lessons to search 18 reductions per parent.
  Even on longer examples, fitting reductions must agree on their
  five-input functions. Checks require exact arithmetic and independent
  Mind execution. The underlying arithmetic grammar, traversal options,
  two-generation limit and acceptance tests are supplied.
- **Evaluation.** All competing programs forecast the same reserved
  readings before Pi requests any of them. The admission test compares
  each new active method with the history immediately before its addition.
  A parent and child can enter together, but the child must verify
  something its parent could not. A changed earlier comparison, ambiguity
  or failure anywhere in the batch blocks the entire write.
  `Method status` reconstructs the evidence from source identities.
- **Application.** The [scheduler](src/pi/rotas.pi) uses the selected
  program for missing durations. A fixed dynamic program minimizes total
  minutes over distinct workers. It can decline even when the cheapest
  measured assignment looks attractive, because an unknown pair might
  improve it.

The [paired benchmark](tools/benchmark_methods.py) teaches additive and
multiplicative arithmetic in one profile. It gives the experimental copy two seven-cell
rota lessons and two separate five-cell grids for admission. Only then
does it generate fresh questions for both frozen profiles. Each schedule
has seven workers and three jobs. Python scores all 210 assignments using
hidden factors and accepts every tied optimum. No optimal pair is listed
in the rota. Grid questions use distances 3, 5, 7 and 9.

```sh
python3 tools/benchmark_methods.py out/chat --rounds 12 --seed 279151328 --fixed-control out/t_g2
```

| Fresh cases across both families | Before rota lessons | After rota lessons |
| --- | ---: | ---: |
| Correct missing values | 24/96 | 96/96 |
| Minimum-total schedules | 0/24 | 24/24 |
| Disconnected pairs declined | 48/48 | 48/48 |
| Incorrect answers | 0 | 0 |

The optional control builds a temporary native chat restricted to the
first reduction, combining the first three cells in order. It still
learns the parent law and must pass fitting, proof and independent
checks. The fixed step matched the 18-candidate search on all counts,
including 96 estimates and 24 schedules. This experiment demonstrates
the value of longer paths. It leaves the benefit of searching for the
step unresolved.

The gains are on synthetic additive and multiplicative data with a
shared two-role structure. Both adapters, the scheduling objective
and the optimizer are supplied. The experiment tests transfer of
learned arithmetic and reduction steps within that structure. It
does not establish general learning across arbitrary domains.

### Learning from a scheduling request

The [goal handler](src/pi/rotagoal.pi) can choose independent lessons,
check a proposed method, study the requested rota, gather setup readings
and retry the original job list within one turn. The [chat guide](docs/chat.md#learning-across-tables-and-schedules)
covers explicit research, automatic first use, restart and cancellation.
The request and its source digest can survive a failed attempt. A renamed
copy with the same worker and job pairs is excluded from the experiment.
The selection limit is 32 distinct candidate settings lists, with up to
six lessons and six tests. This is a bounded heuristic and can miss a
useful lesson in a large collection.

**Fixed-fee arithmetic.** If ordinary synthesis finds no reversible law,
Pi can try a translated version of the same 192 expressions. For a
three-cell path `x, y, z` with measured fourth cell `v`, the supplied
calibration model is `(x-k)(z-k) = (y-k)(v-k)`. Two distinct informative
rectangles must identify the same nonzero integer offset within ±1,000,000.
The learner must still find a unique arithmetic rule and verify its
reserved predictions. By default the first two three-cell exercises on a new table
calibrate a local offset. At least two other exercises remain for checks.
The original programs forecast all cells before calibration. Only the
translated program uses the calibration values. The [tests](tools/test_centered.py)
cover both signs, different offsets, longer paths, ambiguity, stale lessons
and tampered evidence. The translation model is supplied by the developer.

**Joint decision.** The [scheduler](src/pi/rotas.pi) enumerates up to
24 job orders. For each position it adds the receiving worker's marginal
setup time to each possible labor cost. It finds the minimum assignment
for each order with a subset dynamic program. This assumes the setup
meter depends on the job sequence and current worker. It cannot model
arbitrary dependencies on earlier worker identities. In the [demo](examples/autonomy.in)
the best of 1,260 order and worker combinations costs 87 minutes. Restricting
the search to minimum-labor assignments raises the best total to 114.

**Paired evaluation.** The [generator](tools/benchmark_autonomy.py)
draws new tables, names, setup costs and device fees for each case.
Both profiles see identical files and use the same native optimizer.
The parent learns the two ordinary rules with explicit commands. The
other profile gets one `Solve rota` request. Every missing duration has
a three-cell path, so this comparison isolates the new arithmetic from
recursive reduction. Python checks each result against all assignments
and orders using hidden factors and transitions. The quoted times are
from one Linux run during testing and include native process startup.

```sh
python3 tools/benchmark_autonomy.py out/chat --rounds 12 --seed 279151328
```

| Family, 12 cases each | Parent optimum | Solve optimum | Declined, parent / Solve | Retained readings, parent / Solve | Seconds, parent / Solve |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sum | 12 | 12 | 0 / 0 | 1,138 / 1,330 | 1.33 / 2.12 |
| Product | 12 | 12 | 0 / 0 | 1,134 / 1,326 | 1.36 / 1.66 |
| Product with a fixed fee | 0 | 12 | 12 / 0 | 384 / 1,326 | 0.42 / 1.80 |
| Ambiguous | — | — | 12 / 12 | 384 / 576 | 0.43 / 0.36 |
| Inconsistent core | — | — | 12 / 12 | 384 / 576 | 0.40 / 0.30 |
| Visible worker exception | — | — | 12 / 12 | 384 / 576 | 0.38 / 0.42 |
| Inconsistent setup | — | — | 12 / 12 | 960 / 1,152 | 1.08 / 1.03 |

There were zero wrong answers and zero lost successes. Both arms have
the same per-device limits. The automatic run retained 6,862 distinct
readings versus 4,768 and referenced 2,268 extra validation cells by
digest. Counts omit repeated reads and discarded observations. Time to
first decision totaled 7.69 seconds versus 5.42 across 84 versus 383
launches. These workflows perform different amounts of work.

Against the best sequence for any minimum-labor assignment, joint
planning won 27 times and tied nine times. Totals were 15,814 and
19,752 synthetic minutes respectively. The benchmark uses four workers
and two or three jobs. The [joint tests](tools/test_joint_rotas.py) also
exercise eight workers and four jobs. All optima depend on the simulated
laws. An exception confined to an unobserved pair can be undetectable.

### Learning a two-reading calibration procedure

An experiment can fail because Pi chose redundant measurements even
when it already knows the right arithmetic. The [native learner](src/pi/calibration.pi)
can now synthesize a small program for deciding which measurements to
skip. Only the second decision can depend on a measured fourth cell.

1. Reproduce a fixed-fee lesson. Choose two fitting rectangles that
   each contain four distinct values and jointly identify the offset.
   The original lesson's reserved predictions stay out of practice.
2. Recombine the first rectangle's four values into 64 ordered triples.
   Also vary each slot at two scales around the origin. The parent
   expression supplies exact in-range outcomes. The existing estimator
   labels which pairs failed to calibrate.
3. Test three local equality conditions and 24 ordered ways to match
   the three inputs with three of the first rectangle's four values.
   Retain conditions that explain failures without excluding useful
   examples. An incomplete search cannot submit a proposal.
4. Freeze the program. Verify its classifications on the second set of
   recombinations. Require both original rectangles to remain usable
   together in either order. [Admission](src/pi/calibrationstate.pi)
   requires success on a separate table where replay of the original
   first-two policy fails. Neither a failure nor a tie permits a retry
   on another table in that experiment.

The selector sees the spanning tree, available paths and at most one
calibration result. It never gets the source map or the answer key.
Each study uses two calibration readings beyond the tree and predicts
every remaining chord before checking any of them. At least two checks
are required. The procedure is regenerated against current sources on
restart. Older fixed studies and formula comparisons retain their original
selection rule. [Tests](tools/test_calibration.py) include changing only
the first result, changing unobserved values, a truncated search, evidence
tampering, rollback and transfer from a price grid to a worker schedule.

The [benchmark](tools/benchmark_calibration.py) uses new names, prices
and fee levels after training. It compares native studies against two
independent references. One picks the best fixed pair in hindsight for
each group of identical visible inputs. The other computes a provisional
fee from the first observation and uses it to avoid a redundant second
rectangle. All require two distinct informative rectangles.

```sh
./build.sh examples/native/chat.pi
python3 tools/benchmark_calibration.py out/chat --rounds 12 --seed 279151328
```

| Correct hidden prices | Original first two | Best fixed pair | Learned | Analytic adaptive |
| --- | ---: | ---: | ---: | ---: |
| Dense tables | 48/48 | 48/48 | 48/48 | 48/48 |
| Repeated columns | 0/48 | 48/48 | 48/48 | 48/48 |
| Uninformative first rectangle | 0/48 | 48/48 | 48/48 | 48/48 |
| Identical initial readings | 96/144 | 96/144 | 144/144 | 144/144 |
| Total | 144/288 | 240/288 | 288/288 | 288/288 |

In each of 48 groups of three, one of four candidate paths is
uninformative. Each pair among the remaining three duplicates a
constraint in one of the three tables. Committing to a pair before
seeing the first result therefore caps coverage at two per group.
Pi changed its second choice in every group. Both native procedures
declined 24 ambiguous and 24 inconsistent controls without wrong
answers. The learned procedure retained every previous success.
Its successful studies recorded 576 calibration readings and 1,296
separate checks, in addition to the tree values.

This gain is specific to the two-rectangle evidence requirement.
A single informative rectangle can algebraically identify a fee.
The learned policy matched the supplied adaptive comparison. The
arithmetic model, comparison language and admission criteria are fixed.
The more complete workflow also took longer. One Linux run spent
7.05 seconds on learned trials and 3.30 on original trials, including
fixture writes, study, restart, prediction and journal checks.

### Replay, evidence and checkpoint integrity

- Chat saves the result, proof and eligible word correction together.
  A failed calculation clears that answer. Managed restart and rollback
  preserve their association. Older unlinked fields are discarded.
  [Regression tests](tools/test_answer_memory.py) check the journal bytes.
- [Ordinary improvement](src/pi/judge.pi) and replay must retain prior
  individual validation and verified practice successes. A held-back
  comparison can veto an ordinary promotion. [Replay publication](src/pi/deployment.pi)
  records both policies and a generation, verifies the backup and makes
  the candidate visible last. Cooperating writers serialize changes.
  The [frontier check](src/pi/frontierscores.pi) ties an aggregate score
  to the solver, profile, effective settings, duration, suite digest and
  count. A comparable decline restores the previous policy only while the
  same winner is active. Missing evidence cannot certify a win.
  [Synthetic tests](tools/test_deployment.py) include a 9-to-7 regression,
  interrupted writes, stale results and a second promotion. This tests
  process interruption. Power-loss durability has not been demonstrated.
- A meter rechecks every recorded observation against the active source.
  A transition procedure can roll back past a missing final teacher when
  the history checksum and structure are intact.
- Ordinary improvement records effective policy keys and a cursor next
  to the genome. Replay checks the search settings of each recorded
  attempt. Both dream drivers cache validation separately from practice
  effort and learned episodes. Losing a baseline validation task blocks
  admission. Run `out/t_replayscorecheck all` after the Linux suite to
  compare all 57 candidates with fresh scoring in both orders.
- Polynomial comparisons are bound to the solver, expression and ordered
  observations. Nightly import and restoration withhold unchecked
  programs and their descendants. A normal query can revalidate a
  legacy profile after a solver change.
- A live session can reuse a teacher after checking the source stamp
  and every saved record byte. The cache is discarded on restart or
  rollback. The launcher acknowledges ordinary commits over private
  pipes. Unchanged data can reuse a digest after a byte comparison.
  Pending observations save the plan kind and context for restart.

## Verified memory across restart

The host life previously had an episode-loading mechanism, but ordinary
profile-based `Sleep` only enabled its output file. The Softwell driver saved
episodes to its database but rebuilt its next active state without them.
Both entry points now use the same `memory_restore` implementation.

Restoration checks program structure and word dependencies before evaluation.
A cyclic or structurally invalid vocabulary fails before the next learning
step. A saved task program must pass the independent verifier against the
current task's training, held, and extra inputs. Tasks outside the selected
half-curriculum can still be checked against the full current curriculum.
Chat memories require a current discovery entry and consistent current
observations, including instrument-source fingerprints. Unknown tasks and
unverifiable generated dreams do not become active real memories.

Accepted records restore the program, domain, attempts, successes, age and
retrieval count. Domain attempt/success totals are reconstructed from accepted episodes without
double-counting duplicate records; the latest record for a name wins. Current
task signatures are recomputed. Replay traces start after restoration and
therefore describe the actual initial vocabulary and memories.

Host checkpoint writes stage the full text, read it back, and then replace
the destination. Vocabulary is committed before episodes, including during
the day, to preserve word references if the process stops between writes.
Incomplete trailing legacy episode records are ignored. A failed replacement
leaves the previous destination intact. These changes protect against partial
process writes; they are not a cross-file transaction, a multi-writer lock,
or a power-loss durability guarantee.

The tests compare host restoration with a fresh process that loads an actual
saved Softwell image. Both recover identical verified state and continue
without re-solving an already learned task. Additional checks cover stale
answers, malformed metadata, changed observations, missing/cyclic word
dependencies, fold accumulator scope, inactive curriculum tasks, duplicate records, incomplete tails, failed checkpoint
replacement, and the ordinary native `Sleep` entry point. The nightly test
also rebuilds a driver after real word admission and restores the episodes
that refer to its learned library.

```
out/pic examples/native/memorycheck.pi out/memorycheck
out/pic examples/native/mind.pi out/memory-mind
python3 tools/test_mind_memory.py out/memorycheck out/chat out/memory-mind
```

This closes an episode-retention gap. It does not unify the two physical
stores or restore every scheduler, dream, optimizer, or search state.
The full Linux suite passed: compiler fixpoint, all 64 golden programs,
51 focused tests, and existing dialogue integration. This includes nine
verified-memory tests and the newly added nightly driver-rebuild check.

## Next research gates

1. Learn when the cost of selecting a search order pays off. Compare
   across machines, independent task families and full study deadlines.
2. Evaluate further generations on independent domains and extend rollback
   across all affected host and Softwell state.
3. Test whether a learned procedure can choose between several table models in one profile and detect interactions beyond separable row and column effects.
4. Test larger circuits and reuse between units. Measure task completion and
   the cost of asking extra questions on independent conversations.
5. Extend coordinated profile recovery to future architecture changes whose
   state or code lives outside the managed profile, without reverting unrelated
   user edits or treating external observations as reversible effects.

## Coordinated profile checkpoints

`./pi` now owns an exclusive managed session. After a completed chat turn with
no background writer, Pi commits the entire profile as one immutable generation.
The generation manifest records every file's SHA-256 and size, including
binary files; unchanged files share storage with earlier generations. A single
atomic `HEAD` replacement publishes the generation. An unchanged profile reuses
its current generation. These archives are local runtime data, excluded from git.

Commands in ordinary chat:

- `Checkpoint Pi` bookmarks the current consistent generation.
- `Checkpoint status` reports the latest committed generation's file count.
- `Rollback Pi` restores the bookmark, including observations added or corrected
  since that point. This differs deliberately from `Rollback search`, which
  retains observations while rewinding the bounded solver.

The native dialogue state is saved alongside the existing journals: facts,
pending interactions, prediction context and trial settings survive restart.
Process handles and Softwell page addresses are not replayed as if they were
valid; the predictor reconstructs its machine page from its saved feedback.
The Python coordinator copies bytes and manages transactions and worker leases.
It does not implement a learner or supply admission certificates.

Before restoration, every archived file is checked. A durable redo record is
then published; the coordinator restores files and removes entries absent from
that generation. If interrupted, the next managed launch finishes the restore
before starting native Pi. A failed restore stops the current chat before it
can handle another request. If a session stops without its final commit, the
next launch returns to its last complete generation. No profile reader/writer
using this managed path is allowed to observe a half-restored profile.

Synchronous tools and background learning workers hold leases. Checkpoint and
rollback refuse while a writer is active, and closing chat joins its jobs before
the final commit.
A surviving worker remains a blocker if its supervisor dies. An interrupted
worker launch with no recorded child identity fails closed and requires process
inspection rather than assuming that it is safe to overwrite the profile.
Recovery revokes the previous session's worker token before initialization, so
a delayed old supervisor cannot acquire its first lease during restoration.

`mindcheckpoint.pi` preserves the complete logical Mind state at phase
boundaries: episode accounting, word activation, scheduling, PRNG/dream state,
failure and retry queues, search counts and history, and the diary. Native
task closures are reconstructed by task identity rather than stored as process
addresses. Text is preserved as UTF-8 bytes and reals as exact IEEE-754 bytes.
The payload digest is checked before decoding. Within an unfinished run,
curriculum and genome changes are refused; completed runs can accept new lessons
and settings before the next day. Restored real memories are independently
reverified, and stale episodes and their accounting are withdrawn together.
Dreams remain explicitly labelled simulations, not observations.

Ordinary managed `Sleep` uses this state and resumes its day numbering instead
of starting again at day one. The Softwell `mindsvc run` entry stores the same
logical checkpoint inside the image with its registry, episode database and
diary, then atomically replaces the image. `run program mindsvc` in managed
chat uses `pi_softwell.swssd` inside the profile, so profile rollback includes
that image automatically. Images with active, blocked or unstarted machine
processes are refused: this is a quiescent Mind checkpoint, not a suspended-OS
snapshot. Empty word registries now save correctly even when a night admits
no words; real word admissions still use their existing certificates.

The transaction covers the managed profile. It does not undo source edits,
external instrument tables, network actions, arbitrary files in `out/`, or
arbitrary live OS/GPU state. Direct tools that bypass the launcher and write
profile files concurrently are outside its exclusion protocol. During a
background job, automatic profile publication waits for quiescence; a crash
returns the whole profile to the last committed generation rather than mixing
new phase files with older dialogue state. Native phase files separately
support exact day/night continuation. Archives currently retain their history;
there is no automatic retention/garbage-collection policy. Files and supported
directory metadata are flushed, but power-loss durability depends on the host
filesystem; Windows directory flushing is not claimed.

Validation: `bash test.sh` passed the compiler fixpoint, all 64 golden programs,
the native dialogue integration checks, and 76 focused tests. After the final
rollback failure guard, native chat was rebuilt and all 26 checkpoint tests
passed again. This covers 77 distinct focused tests in total: the 51 existing
cases and 26 checkpoint cases. The new cases include actual launcher recovery,
interruptions during and after restoration, surviving child processes, exact
host continuation, managed learning jobs, and saved Softwell image replay.
`git diff --check` and Python compilation checks also passed. The checkpoint
driver cross-compiled to a Windows PE32+ executable; Windows execution was not
performed here. `test.cmd` includes the new suite for Windows CI.

## Learning which question to ask

In chat, try [Investigate orchard](docs/chat.md#choosing-what-to-measure).
The initial strategy asks which measurement separates the most pairs of
worlds with different answers. With two questions it can settle four of
six cultivars. Pi notices the remaining ambiguity, practices on modular
arithmetic, and learns to ask about fruit color first. After that, the
useful question depends on the answer. This settles all six cultivars.

[The native planner](src/pi/probeplans.pi) takes a small table of possible
worlds. Each row predicts every measurement and the target decision. Pi must
choose which measurements to request before it knows which row is real.
Every row has equal weight. A disagreement at a terminal branch means
abstention. The score rewards more resolved rows, then fewer measurements
summed over **all** rows, including abstentions. A plan can stop immediately.

[The synthesizer](src/pi/probepractice.pi) counts conflicting pairs or
unresolved rows at a leaf. It builds programs by wrapping each expression
in another simulated choice. Each level combines branch losses by sum or
maximum and either counts measurements or ignores their cost. This yields
8 one-level, 32 two-level and 128 three-level programs. Each competes by
replaying its decisions on every practice row. Ties favor short programs
with fewer distinct instructions. The supplied grammar, task generator,
interpreter, stopping rules and scoring objective bound what Pi can invent.

[The admission check](src/pi/probesearch.pi) requires an increase in
resolution with no individual problem scoring worse on either practice or
validation. It generates the eight validation problems only after picking a
single candidate on 16 practice problems. A live request can trigger this
search but contributes no training or validation rows. Automatic promotion
also requires an improvement on that request. Each subsequent load repeats
the experiment and compares the complete serialized evidence byte for byte.

The initial audit found 59 of 120 practice worlds unresolved. Of those, 36
had identical measurement vectors with incompatible targets. The best
coverage rose from 61 to 68 to 69 as search depth increased from one to
three. Validation improved from 35 to 36 of 60, with 136 measurements
instead of 143. The resulting program counts unresolved worlds and sums
both losses and measurement costs at every level. On this bounded problem
it rediscovers exhaustive finite-horizon planning. Generating and testing
the 168 candidates cost 276,360 column evaluations in practice alone.

### Frozen transfer trials

[Commit 760fc80](https://github.com/Doughboyfressh/CJ3/commit/760fc804288804b81ee8d2a90c53754fde945c39)
fixed the learner, evaluator, three seeds and [source hashes](tools/probe_trials/frozen.json)
before the implementer opened the tasks or competing solvers. A separate
AI agent designed the [generator](tools/probe_trials/suite.py). Two more
independently wrote [a memoized solver](tools/probe_trials/competitor1.py)
and [a bitmask solver](tools/probe_trials/competitor2.py). Each received
the task specification without access to Pi or the evaluation cases. An
additional agent then received only the anonymous problems, could use
computation and submitted [288 decision trees](tools/probe_trials/answers.jsonl).
All agents used the same underlying AI model.

Each seed started with a fresh profile. Pi trained before the generator
loaded. The native checker received only rows, targets and the question
budget, without domain names or feedback. The evaluator checked all
reachable branches and separately computed the best attainable score by
dynamic programming. Each domain had 72 cases and 612 possible worlds.

| Simulation | Greedy resolved | Learned resolved | Greedy measurements | Learned measurements | Cases improved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tram travel after a closure | 293 | 346 | 1,011 | 915 | 43 |
| Cargo lifting moment | 402 | 422 | 848 | 780 | 33 |
| Solar storage bill | 344 | 373 | 948 | 892 | 26 |
| Workshop preferences denied | 462 | 472 | 841 | 788 | 14 |
| Total | 1,501 | 1,613 | 3,648 | 3,375 | 116 |

Pi matched the exact score and all three AI submissions on **288 of 288**
cases. It beat the initial greedy planner on 116 cases and tied on 172.
The improvement included 64 cases with greater coverage and 52 with the
same coverage at lower cost. Across individual worlds Pi gained 149
resolutions and lost 37. Optimizing the whole case can change which rows
remain uncertain. Pi still abstained on 835 of 2,448 worlds. Of these, 374
had conflicting targets with identical readings. Its plans required 42,977
internal column evaluations compared with 4,306 for the greedy planner.
That count excludes training and replay and does not measure elapsed time.

The simulations share a decision format. Pi transfers the measurement
strategy across them, while the generator supplies all candidate models.
These comparisons establish neither broad domain learning nor superiority
over independent AI systems. The cases are now public regression tests.
A fresh blind claim needs a new independent challenge.

To reproduce the comparison on Linux with Python 3.10 or later, run

```sh
./build.sh examples/native/chat.pi out/chat
./build.sh examples/native/probecheck.pi out/probecheck
python3 tools/test_probe_trials.py out/chat out/probecheck
```

[The evaluator](tools/benchmark_probes.py) also accepts new trusted Python
suites and competitors. It executes their code locally. The submitted trees
are replayed separately by the test, with hashes for both inputs and outputs.
