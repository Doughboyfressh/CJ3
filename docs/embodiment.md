# Embodied learning

Our goal is for Pi to learn about its own body and its world through action.
It should notice when its abilities change, explain the evidence, and use
what it learned in another task or language. Try [teaching words through movement](#learn-words-by-walking) or
[finding a crate after it moves](#find-a-crate-after-it-moves).
The [shared task walkthrough](shared-tasks.md) connects these actions to
ordinary numeric learning, verified programs and delivery planning.

## Change the ground and the load

The simulated world has twelve stations in a line. After `Body episode 4 0 1`,
choose `Body terrain ridge 1` before the first visit or delivery. The last
number sets the pack weight from 0 to 3. It stays fixed for that episode.
Earlier lift measurements keep their original conditions.

| Map | What changes along the path |
| --- | --- |
| `plain` | All steps are level. |
| `ridge` | Station 6 is the summit. Walking toward it costs more than walking away. |
| `rough` | The five edges between stations 4 and 9 take more effort in both directions. |

The [simulator](../src/pi/bodyworld.pi) changes energy, fatigue and heat as
Pi walks. A heavier pack can make Pi stop to rest. Pi knows the map and reads
its sensors. It learns how much a step costs by comparing energy immediately
before and after movement. Rest and handling a crate are separate events.
These are simplified simulation units.

Try the [Nova example](shared-tasks.md#find-nova-on-a-ridge). Each completed
visit supplies evidence, including visits during a search. `Body study 4`
lets Pi pick up to four trips within the episode's twelve-visit limit. It
seeks missing measurements and tests a forecast on a new route. In
`Body study trace`, an empty forecast means the cost was unknown before
that trip. Replay checks each choice and prediction against the readings
available at the time. `Body terrain trace` shows the measurements by
surface. A fresh episode returns to the default world.

## Try a lift

Start `./pi` on Linux or `.\pi.cmd` on Windows. In a fresh profile, try

```text
Body predict 5
Body explore
Body name ligero
Body explore
Body name 重い
Body learn
Body means 重い 8
Body choose 5 8
Why?
```

Pi starts uncertain. It follows a sound until it sees the crate, approaches,
reaches, closes its fingers on contact and lifts six units. Nine units overload
the same body. A final attempt at seven narrows its rested limit to six.
Pi can now classify eight as too heavy and choose five. The two words label
the outcomes you showed it. This demonstrates learning two labels from
experience. It does not establish fluency in Spanish or Japanese.

| Command | What happens |
| --- | --- |
| `Body explore` / `Body learn` | Run one trial or finish calibration in up to four trials. Each starts rested. Once the limit is known, both return it without more trials. |
| `Body predict 5` / `Body choose 5 8` | Predict rested liftability or try the heaviest confirmed option in a fresh scene. Pi can abstain. |
| `Body start 12 6` | Place a six-unit crate at station 12. Both numbers range from 1 to 12. Starting a scene preserves previous evidence. |
| `Body auto` | Continue the scene until a lift or overload. After two six-unit successes and a failure it can [investigate](#learn-from-a-failed-lift). With cargo pending, it requests six units. |
| `Body right` | Take one step. Other actions are `left`, `reach`, `grip`, `lift`, `lower`, `release`, `retract` and `rest`. |
| `Body status` / `Body sense` / `Body trace` | Read a summary, a JSON observation, or the current scene's recorded actions and observations. |
| `Body name WORD` / `Body means WORD 8` | Label the latest rested lift or overload with one word, then ask if that word applies to a load. |
| `Body memory` | Review the evidence and labels, including those from earlier sessions. |
| `Body adapt 3` / `Body adapt` | After calibration, change the simulated strength to 1–12 and run a check, or recheck the current setting. The check starts fresh scenes. |
| `Body audit` | Inspect the latest check as JSON, including predictions made before each observation. A null prediction means Pi suspended judgment. |
| `Body work 19` / `Body work 19 trace` | Rehearse moving 1–48 units in batches. Get a summary or a JSON record of lifts, recovery and execution costs. The active scene and saved evidence stay unchanged. |
| `Body watch 4 9` / `Body watch 4 9 trace` | In an eight-job rehearsal, change simulated strength to nine before job four. Pi decides when to check. The trace separates work and checking attempts. |
| `Body shift 4 9` / `Body shift 4 9 trace` | Run the same shift with cargo as the test load. A successful check can also complete part of the shipment. |
| `Body practice 4 9` | Run a cargo rehearsal and keep one observation when it can inform the gain rate. |
| `Body outlook` / `Body outlook trace` | Inspect the estimate and the last 96 informative practice shifts at this starting limit. |
| `Body economy 4 9` | Use the learned rate when deciding whether to check. It may miss more gains. |
| `Body practice reset` | Clear practice history only at the current starting limit. |

To see fatigue, run `Body start 12 6`, `Body auto`, `Body lower`, then
`Body lift`. The second lift fails. Pi leaves the rested estimate alone.
`Body auto` lets Pi rest, grip again and succeed. Inspect `Body trace`.

After launching Pi once, generate an interactive replay of an isolated first
trial. Open the resulting HTML file locally. The generator uses a temporary
profile and requires no web service.

```sh
python3 tools/body_replay.py out/pi-chat out/body.html
```

On Windows run `python tools/body_replay.py out/pi-chat.exe out/body.html`.

## Change the body and reuse the knowledge

Try these prompts with the original six-unit body.

```text
Body learn
Body work 19
Why?
Body adapt 3
Body audit
Body work 19
Body work 19 trace
```

The first plan uses four lifts. Moving the smallest crate first saves a
rest break. After the change Pi revises the limit to three and takes seven
lifts. The number in `Body adapt 3` sets the simulator's strength. The
[decision rule](../src/pi/bodyadapt.pi) sees only the old estimate and
observations. The user initiates this check. During a shift Pi chooses when to check.

Pi first retests the largest load it could lift, then the smallest one it
couldn't if needed. If the result conflicts with its prediction, Pi repeats
the lift at a different station. It discounts tired attempts and suspends
the update if the two rested observations disagree. Once confirmed, the
change tells Pi which side of its old limit to search. Its [search
policy](../src/pi/bodyprobe.pi) minimizes the expected sum of trials and
overloads with equal weight for each remaining possible limit.

The [batch planner](../src/pi/bodywork.pi) uses the largest confirmed safe
load. It simulates placing a partial crate at different points among full
crates. A lower bound on fatigue lets it stop when no plan with the same
number of lifts can need fewer rests. The controller lowers and releases
each crate before the next arrives at the same station. Energy, heat and
fatigue carry over. The trace counts execution actions and virtual CPU
steps, excluding time spent comparing plans.

Words keep their original meaning. If a word labeled an overload, it still
means too heavy after a strength increase, even when Pi can now lift the
original crate. Existing profiles keep their original format until the first
check. The new format saves the previous boundary trials, the latest audit
outcomes, the active scene and the original evidence behind each word. Pi
replays the audit and checks the results when it loads the profile.

## Decide when a check pays for itself

After `Body learn`, try `Body watch 4 9`, then `Why?`. In this example the
six-unit body checks before the fourth job. Try `Body watch 7 9` with the
same workload. Familiar loads still succeed after the later gain, so the
body has no evidence that its limit increased. Compare `Body watch 7 3`.
If an ordinary lift unexpectedly overloads, Pi checks immediately and
replans only the undelivered part. Each job starts rested. Fatigue carries
through its lifts until completion or a fresh restart after an overload.
The rehearsal preserves the active body and its memory.

For a custom trace, enter the change position and new simulated strength,
then 1–96 historical job sizes, a vertical bar, and eight new job sizes.
Each size is between 1 and 48. For example, try these lines in chat.

```text
Body watch 4 9 5 4 3 2 | 5 4 2 3 4 2 6 4
Body watch 4 9 48 48 48 | 48 48 48 48 48 48 48 48
```

The [timing policy](../src/pi/bodytiming.pi) fits eight thresholds from the
frequency of job sizes in the supplied history. The short command supplies
an example history. Before each job, Pi can spend one voluntary check per
shift. It sees the current job size and position. Only the [simulated
world](../src/pi/bodywatch.pi) receives the change time and new strength.
An emergency check after a failed lift counts separately and cancels any
unused voluntary check.

Pi works backward from the last job. It estimates how many shipment lifts
a check could save now and later, subtracts the expected number of check
attempts, then compares that value with waiting. It can skip the check
entirely. The calculation assumes one increase with a uniformly distributed
time and higher strength. Pi learns the job distribution. The change model
and decision algorithm are supplied.

### Timing evidence

The [timing tests](../tools/test_body_timing.py) compare policies on two
sets of 3,072 previously unseen eight-job schedules. The score counts extra
shipment lifts compared with knowing the strength at every job, plus each
attempt used for confirmation and recalibration. Lower is better. The tests
use measured native audit costs and the minimum lift count for each job.
They check decisions against an independent calculation using exact fractions.

| Workload | Optional check | Best fixed slot | Always spend the check at a chosen time | Never check |
| --- | ---: | ---: | ---: | ---: |
| Uniform job sizes | 31,730 | 35,731 | 34,615 | 54,553 |
| Mostly small jobs | 10,140 | 17,552 | 17,982 | 15,224 |

Always spending the check reduces excess shipment lifts but can cost more
than doing nothing on small jobs. The optional policy skipped 1,578 checks
in the first set and 2,467 in the second. These scores cover hidden gains
and count attempts. They do not measure wall time, walking, motor energy
or performance under arbitrary changes. Separate native chat tests exercise
losses, unchanged strength, late gains, partial delivery and overload recovery.

## Can a strength check do useful work?

Try `Body learn`, `Body shift 4 9`, then `Why?`. The fourth job needs
48 units. Pi has only ever confirmed six. It tries seven, carries the
load, then repeats the lift at a second station. During the search for
the new limit it lifts nine and fails at eleven and ten. The three
successful trials have already moved 23 units. Only 25 remain.

`Body shift` accepts the same history, jobs and hidden change as `Body watch`.
It has the same allowance of one voluntary check. Its [timing calculation](../src/pi/bodytiming.pi)
compares the cost of waiting with trying the old limit plus one on the
current shipment. It considers all stronger bodies and the loads each
would lift during the search. It skips jobs too small for that first probe.
Only the simulator gets the actual strength and change time.

The [controller](../src/pi/bodycargo.pi) designates a trial as cargo
before the lift, provided the full load fits in the outstanding order.
A successful calibration lift with a separate test weight gets no credit.
If the first probe fails, Pi can rule out a gain at that moment. It still
needs to try ordinary work to find out whether its strength has fallen.
An unexpected failure at work starts confirmation at the failed load,
even when lighter than the remembered limit. Successful loads earlier
in the same job still give a lower bound. No evidence carries across a
job boundary for this purpose.

Each job starts rested. Lowering, release, moving to the second station,
resting, testing and finishing the order now share one body within the job.
Fatigue, heat and energy survive even an overload. The packing search
still models a rested start for the remainder, so it can miss a better
rest schedule. The trace puts all deliveries in `jobs[].loads`. An attempt
that delivers cargo counts once in `work_attempts`. The other trials
count in `check_attempts`. Add trial actions, rests and virtual CPU steps
to the job rows to get total costs. The rehearsal leaves the profile alone.

### Measurements

Two paired [native chat runs](../tools/benchmark_body_watch.py) used seed
902613 and 1,152 shifts each. Each initial limit and change position received
one history and schedule tested against all 12 final strengths. Both
policies got the same inputs. Each workload includes 528 gains, 528 losses
and 96 unchanged controls.

| Workload and command | Gains found | Losses found | Attempts | Actions | Overloads | Rests |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform, `watch` | 207 | 525 | 69,687 | 311,506 | 2,730 | 21,487 |
| Uniform, `shift` | 296 | 525 | 67,151 | 280,869 | 2,422 | 23,836 |
| Mostly small, `watch` | 102 | 412 | 30,364 | 130,236 | 1,979 | 5,290 |
| Mostly small, `shift` | 160 | 412 | 29,070 | 112,419 | 1,566 | 6,693 |

Both completed every shipment and kept every unchanged estimate. Cargo
checks found more gains at lower total cost in actions, with more rests.
Late gains and changes that no ordinary lift can expose can still be missed.
The action comparison includes the change in station routing. These are
simulation counts, not elapsed time. To reproduce after launching Pi, run

```sh
python3 tools/benchmark_body_watch.py out/pi-chat --suite uniform
python3 tools/benchmark_body_watch.py out/pi-chat --suite uniform --command "Body shift"
```

Repeat with `--suite small`. The separate [timing test](../tools/test_body_shift_timing.py)
uses exact fractions and the 6,144 gain-only schedules from the previous
experiment. It checks native decisions and scores them using measured audit
paths and minimum production lifts. Gains detected rose from 1,141 to 2,274.
Excess attempts fell from 41,870 to 35,287.

## Learning from changes Pi could have seen

Try these commands in a fresh profile.

```text
Body learn
Body practice 8 9
Body outlook trace
Body practice 1 9
Body outlook
Body economy 4 9
Why?
```

The first practice shift checks at job four. The increase to nine happens
later. A stable shift would have looked identical. Pi records `-4`, meaning
no gain by job four. In the second shift Pi confirms a gain by job four and
records `4`. A shift with no eligible check contributes no reading. This
prevents a long run of tiny orders from teaching Pi that gains are rare.

`Body practice` and `Body economy` also accept the custom history and jobs
shown for `Body watch`, or a trailing `trace`. Practice uses the ordinary
`Body shift` policy even when economy would abstain. It tracks the first
eligible slot using the original policy and the job sizes observed so far.
If an earlier confirmed loss cancelled that check, the one-change model
rules out a gain by the assigned slot. Pi records one negative result at
that slot. This keeps the sample from excluding early losses. A loss after
a negative check supplies no second reading.

The [rate estimate](../src/pi/bodyrate.pi) uses the last 96 signed readings
per initial limit. Under the launcher these records survive a restart and
participate in checkpoint and rollback. The active pose, strength and word
evidence remain untouched. The ordinary shift and watch commands never
train on evaluation jobs or change their decisions based on this history.

The model considers 33 equally weighted possible gain rates from 0 to 1.
If the rate is p and a gain is equally likely to begin at any job, the
probability of finding a gain by job j is p × j / 8. A negative reading
has probability 1 − p × j / 8. The posterior mean, rounded to the nearest
part per thousand, sets the price of checking in `Body economy`. The
planner rounds this cost upward before comparing with waiting. It still
assumes uniformly distributed higher limits. The estimate applies to
workloads where gain timing and magnitude are independent of order size.

### Cost of checking less often

The [mixed-shift benchmark](../tools/benchmark_body_practice.py) compares
the two cargo policies on 1,920 held-out shifts per mixture. At each initial
limit from 2 through 11, each seed supplies 96 practice shifts and 96 new
tests. Loss probability is 10% in each mixture. The rest are gains or
unchanged bodies. Each pair below gives **ordinary shift → economy**.
Practice costs are excluded from both evaluation totals.

| Chance of gain | Gains detected | Attempts | Overloads | Actions |
| --- | ---: | ---: | ---: | ---: |
| 5% | 45 → 1 of 95 | 91,206 → 90,169 | 2,081 → 689 | 380,838 → 378,203 |
| 45% | 439 → 275 of 874 | 86,564 → 86,460 | 2,088 → 1,608 | 362,783 → 362,333 |
| 85% | 824 → 799 of 1,647 | 81,647 → 81,661 | 2,081 → 2,043 | 343,658 → 343,665 |

Both policies found 564 of 568 losses and made no false changes. When
gains were common the learned policy used slightly more attempts. When
gains were rare it avoided many overloads but left almost all gains
undiscovered. This is why applying the learned rate is optional.

```sh
python3 tools/benchmark_body_practice.py out/pi-chat --seed 187103
python3 tools/benchmark_body_practice.py out/pi-chat --seed 911761
```

## When the same body returns

Try this in a fresh chat with the original six-unit body.

```text
Body learn
Body shift 8 9
Body return 8 9
Why?
```

Both rehearsals use the same first eight orders. The ordinary shift
tries seven units on job four, before the increase. It finishes believing
the limit is six. When Pi expects another shift, it waits until job eight.
It confirms nine and uses that estimate for the next eight jobs. Both
rehearsals leave the active body unchanged.

`Body return` values a discovery over eight additional jobs using the
historical distribution of order sizes. Practice supplies the estimated
chance of a gain if available. Without practice the planner assumes a gain
will occur. The simulated body can change once during the first shift.
Its strength and Pi's estimate carry forward. Each job starts rested.
Pi can schedule **one voluntary check in the first eight jobs**. An
unexpected overload can trigger recovery during either shift.

Use `Body return 8 9 trace` to inspect the default pair. For custom trials
supply 1–48 past sizes followed by two groups of eight orders. The same
input works with `Body shift` and, after practice, `Body economy`. Both
plan for eight jobs and then use the resulting estimate on the return.

```text
Body return 8 9 20 32 30 44 45 30 31 28 | 12 14 6 48 19 6 23 35 | 31 6 12 23 44 18 30 40
```

The [paired benchmark](../tools/benchmark_body_return.py) uses 96 practice
shifts and 96 held-out pairs per starting limit from 2 through 11, for
each gain probability. Loss probability is 10%. Each policy delivers the
same 46,080 orders. Counts include all attempts during evaluation and
exclude practice. The planner never receives the return orders in advance.

| Policy | Gains found at 5% | At 45% | At 85% | First shift attempts | Return attempts | Total attempts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shift | 29/60 | 206/410 | 386/814 | 129,265 | 130,192 | 259,457 |
| Economy | 7/60 | 144/410 | 374/814 | 128,621 | 130,771 | 259,392 |
| Return | 20/60 | 313/410 | 665/814 | 131,581 | 123,246 | 254,827 |

Compared with Shift, Return spent 2,316 more attempts on the first shift
and saved 6,946 on the second. It found 998 of 1,284 gains, up from 621.
In the rare-gain group it found nine fewer gains than Shift. Economy
used the fewest attempts in that group, 92,621
against 92,659 for Return. All three recovered all 300 losses and left
every unchanged limit intact. These results depend on strength lasting
through the second shift and on a shared distribution of orders.

```sh
python3 tools/benchmark_body_return.py out/pi-chat --seed 774839
```

## Causal recovery without fatigue labels

This experiment carries one body's energy, heat and fatigue across every cargo
and job. Its hypothesis is that an intervention is more useful than a simulator
label: after an undifferentiated failed lift, rest for a recovery horizon fitted
from earlier-episode records and retry the same cargo. A successful retry is
evidence for a temporary loss of capacity. Only repeated failures after
recovery and a confirmation justify searching for a new rested limit.

The [native experiment](../src/pi/bodyfatigue.pi) never supplies `fresh`,
energy, temperature, fatigue, capacity or the detailed failure event to this
decision. Its learner-visible trace contains only lifts, rests, loads, the
current estimate and `lifted`/`failed`. The grader independently replays the
body equations from those actions and rejects a trace that exposes a hidden
field. It also checks that identical observable prefixes produce identical
next decisions.

Across 114 held-out streams, including every one of the 66 possible strength
losses and 24 stable controls, each of three policies delivered every shipment.
The recovery horizon was the maximum of supplied prior records and was two
rests in these runs.

| Policy | Stable wrong / revisions | Stable rests | Loss wrong | Loss attempts | Loss rests |
| --- | ---: | ---: | ---: | ---: | ---: |
| First failure is permanent | 22 / 123 | 1,292 | 74 | 27,405 | 7,422 |
| Always recover first | 0 / 0 | 1,728 | 0 | 8,589 | 17,178 |
| Causal retry | 0 / 0 | 1,344 | 0 | 12,122 | 7,984 |

Causal retry removed every false stable revision and every missed detectable
loss. It used 53.5% fewer rests than always-recover on loss streams, but 41.1%
more lift attempts. It was not uniformly cheaper: on the three stable
maximal-load cases at strengths 10–12 it used 2–12 more rests than the
always-recover baseline. That negative case remains in the evidence.

```sh
out/t_g2 examples/native/bodyfatiguecheck.pi out/bodyfatiguecheck
python3 tools/test_body_fatigue.py out/bodyfatiguecheck
```

## Invent a lift test

Try these prompts in a fresh session under `./pi` or `pi.cmd`.

```text
Body invent
Body diagnose 2 0 1
Why?
Body challenge
Body diagnose 2 0 1
Body challenge deep
Why?
Body instrument
```

A six-unit body lifts the same six-unit crate twice and then fails.
Pi must predict what would happen after recovery to the original crate
and a separate six-unit reference. The first procedure gets the station
two example wrong. It thinks only the reference will lift. The challenge
uncovers that both will lift and revises the procedure. The deeper
challenge exposes additional mistakes.

| Command | Effect |
| --- | --- |
| `Body invent` | Learn from 12 station-one rehearsals, or recall the existing procedure. |
| `Body instrument` | Describe the current procedure. |
| `Body challenge` | Check 24 cases on two additional approaches. Learn from contradictions. |
| `Body challenge deep` | Run all 270 cases, including repeated reaches and a long approach that exhausts the body. |
| `Body diagnose 2 2 5` | Run a simulated trial at station 2 with a five-unit increase in the original crate's mass. |
| `Body consult` | Ask for the next measurement without opening the simulator. After the deep challenge try `Body consult 0`, then `Body consult 0 1`. One means lifted and zero means failed. |
| `Body forget instrument` | Remove just this procedure from the chat profile. |

For `Body diagnose STATION CHANGE SIZE`, use stations 1–12 and sizes 1–5.
Change 0 keeps both limits unchanged and ignores size. Change 1 lowers
strength. Change 2 increases the mass of the original crate. Only the
simulator gets the settings. The procedure is specific to a six-unit
starting limit. These rehearsals leave the active scene, names, calibration
and practice history unchanged. The managed chat saves the procedure
across launches and includes it in checkpoint and rollback.

Append `trace` to invent, instrument, challenge or diagnose for JSON.
Each operation number divided by four gives the object (integer quotient,
zero for the original or 1–6 for a reference) and the remainder gives
the number of rest steps. A model contains the first operation, follow-ups
on failure and success, then predictions for 00, 01, 10 and 11. A stopped
branch repeats its prediction. A value of −1 means stop for a follow-up
or unknown for a prediction. Predictions 0, 1 and 2 mean both lift,
neither lifts and only the reference lifts, respectively.

### How the test is learned

The [simulator](../src/pi/senseworld.pi) measures the two target outcomes
on separate copies of the failed scene after three rest steps each.
It also tries each of 28 operations, then each of 28 continuations from
the state left by the first probe. Each training row costs 812 simulated
probe attempts plus two target measurements. Matched controls remove
the extra heat, energy and fatigue changes caused by failing with a
heavier crate. The [learner](../src/pi/senselearn.pi) receives only the
binary outcome tables and measured targets. It never sees station,
failure labels, force, physiology or which change the simulator made.

The search covers 28 × 29 × 29 possible plans by optimizing the two
branches independently. It first maximizes the number of examples
resolved without conflict. Ties favor fewer grip, lift and rest commands,
then fewer probes and earlier operation numbers. Empty or conflicting
leaves abstain. The [compiler](../src/pi/sensecpu.pi) translates the
seven integers to 24 Softwell words. The guest takes only previous lift
bits and returns the next operation or prediction. The host executes
movements and accounts for their cost. Saved data cannot supply arbitrary
machine code.

The [challenge](../src/pi/sense.pi) scores each prediction against the
two rested observations. Each counterexample contributes a new full
measurement table. A replacement has to replay all its training examples
in Softwell and pass the entire challenge. Starting with changes of one
and three units, the first challenge adds one example. The deep challenge
replays the search from the original 12 examples, varies repeated reaches
and includes changes up to five units. Its trace retains the earlier model,
probe results and rested observation at each of four revisions.

| Challenge case | What the previous test predicted | What lifted after recovery |
| ---: | --- | --- |
| 1 | Only the reference | Both |
| 39 | Neither | Only the reference |
| 93 | Neither | Only the reference |
| 241 | Only the reference | Both |

The test after three revisions passed the first 240 cases. Then we found
a 58-action route that left the body at 95 fatigue after failure. The
reference lifted after three rests, but lifting it tired the body enough
to spoil the immediate retry. The original crate had never changed.
We added 30 variants of this route. The fourth counterexample changed
the order of the measurements.

1. Rest three steps and try the original crate. If it lifts, stop. The
   failure looks temporary.
2. If it fails, rest one step and try a known six-unit reference. A
   success suggests the crate became heavier. Another failure suggests
   the body became weaker.

The search chose this order and timing. We supplied the measurements,
possible actions, cost rule and three interpretations. Under these rules
three rests leave at most 10 fatigue, at least 90 energy and a temperature
of 20. Even after trying the heaviest allowed crate and failing, one more
rest and a grip leave at most 17 fatigue and enough energy to test the
reference at full strength.

### What transfers

The [route tests](../tools/test_sense_transfer.py) cover 198 combinations
at stations 2–12, but there are only 20 distinct post-failure physical
states. A walk followed by rest often erases differences in the approach.
The first correction changes 192 correct trials to 197, yet both procedures
get 19 of the 20 states right. The mistake moves from a temporary failure
to a heavier crate.

The [stress tests](../tools/test_sense_stress.py) include 40 development
histories with three scenarios each. We selected
[70 additional histories](../tools/sense_holdout.jsonl) across seven
fatigue bands before discovering the fourth counterexample. No resulting
energy, heat and fatigue triple overlaps training, challenge or development
cases. Each additional history has five change magnitudes, two control
settings and three scenarios, giving 2,100 cases and 1,118 distinct starting
states. Cases sharing a history are related. Both sets are now public
regression tests.

| Procedure | Correct on 120 development cases | Correct on 2,100 new cases | Rests on new cases | Total actions on new cases |
| --- | ---: | ---: | ---: | ---: |
| First learned test | 84 | 1,772 | 4,200 | 13,728 |
| After one counterexample | 112 | 2,016 | 5,600 | 12,600 |
| After three counterexamples | 120 | 2,100 | 6,300 | 16,100 |
| After four counterexamples | 120 | 2,100 | 7,700 | 14,700 |
| Original first, two rests before each attempt | 119 | 2,100 | 7,000 | 14,000 |
| Original first, three rests before each attempt | 120 | 2,100 | 10,500 | 17,500 |

Both fixed tests stop if the original lifts. The final test used 5% more
actions than the two-rest rule on the 2,100 cases. On another 150 cases
at fatigue levels 90 through 94, the third revision missed 10 and the
fourth got all 150 right. Total
actions include lowering and releasing a successful first lift before
changing crates, which the learning cost leaves out. The table excludes
common preparation, training, grading and guest execution time. The
diagnosis trace reports guest instructions separately. The comparisons
do not establish transfer to new physics or an unknown starting limit.

An optional [wider replay](../tools/sense_sweep.py) generates 8,547
preparations under a limited set of movement sequences up to 64 actions.
It includes cases already seen above and omits the extreme approach
that broke the third revision. The 256,410 trials cover 107,718 distinct
starting states. Counting repeated cases, the final test got all right
in 1,794,870 actions. The two-rest rule missed 110 cases in 1,709,840
actions. The three-rest rule got all right in 2,136,750 actions.

To reproduce from the repository root on Linux, run

```sh
./build.sh examples/native/sensecheck.pi out/sensecheck
python3 tools/test_sense_learning.py out/sensecheck
python3 tools/test_sense_transfer.py out/sensecheck
python3 tools/test_sense_stress.py out/sensecheck
python3 tools/sense_sweep.py out/sensecheck  # optional, several minutes
./build.sh examples/native/chat.pi out/pi-chat
python3 tools/test_sense_chat.py out/pi-chat
```

## Learn from a failed lift

In a fresh profile, start `./pi` or `pi.cmd` and enter

```text
Body episode 2 0 1
Why?
Body episode trace
Body next 6
Body trace
```

The first command starts a new active scene. Pi walks to station two,
lifts the same crate twice and fails on the third attempt. No instrument
is required in advance. Softwell runs the learned test, choosing each
probe from earlier lift bits. The body actually performs the probes.
The first prediction is that the crate got heavier. Two rested lifts
contradict it. Pi learns a correction. The next load moves in the same
world, carrying forward position, fatigue, heat, energy and time.

Exit and restart. Run `Body episode 2 0 1 trace` again. In the same
starting conditions the revised test tries the original after two
rests, recognizes a temporary failure in four actions and skips the
extra checks. The first run used eight diagnostic actions and twelve
verification actions. A profile with earlier lessons can behave differently.

To reach the same failure manually, start with `Body start 2 6`. Use
`Body right`, `Body reach`, `Body grip`, then `Body lift`, `Body lower`,
`Body lift`, `Body lower`, `Body lift`. Use `Body auto` to investigate.
If the experiment and the follow-up load will not fit the 64-action
scene, ordinary motor recovery remains available.

| Command | Effect |
| --- | --- |
| `Body episode STATION CHANGE SIZE` | Replace the active scene with this trial. Stations are 1–12. Change 0 leaves the body and crate unchanged, 1 reduces strength and 2 increases crate mass. Size is 1–5 and ignored for change 0. |
| `Body episode` or `Body episode trace` | Recall the current result or its JSON record. |
| `Body next N` | Request a new load of 2–6 units once. Pi chooses it for a temporary failure or heavier original. With evidence of weakness or uncertainty, Pi tries one unit. |
| `Body auto` | Investigate a qualifying failed attempt or take the pending cargo decision with a six-unit request. |
| `Body trace` | Inspect all frames from the approach through the last movement. |

Append `trace` to the scene or cargo command for JSON. `prediction`
records the initial answer. `ops`, `bits`, `steps` and `actions` describe
the guest's measurements, results, retired instructions and physical
commands. If a lasting change or an unknown result was inferred using
only short rests, Pi spends three rest steps before each of two new
lifts in the same scene. `checks` gives their results in original and
reference order. `observed` is the resulting classification, `revised`
indicates a program change and `check_actions` counts those extra
commands. `choice` and `lifted` show the actual cargo decision and
outcome. `tick` counts all world actions, including cleanup and cargo.

The [learner](../src/pi/episodelearn.pi) keeps distinct verified
observations, including correct predictions. It evaluates alternative
probes on copies of the earlier state. Only the later physical checks
supply the live target. A replacement must replay training, retained
observations and any previously recorded challenge. Fitting allows
64 rows including the 12 original rehearsals. A rejected update leaves
the previous instrument intact. The procedure and evidence survive
restart, subject to the normal profile checkpoint and rollback rules.

The [replay record](../src/pi/episodehistory.pi) preserves the test
used at the time. Learning a different program cannot rewrite past
movements. A manual move cancels an outstanding cargo decision.
`Body work`, `Body shift` and `Body diagnose` remain rehearsals. The
experiment does not rewrite stable calibration or labels. The starting
limit must be six. A new episode resets the physical scene.

### What affects the next lift

The [paired replay](../tools/test_episode_transfer.py) compares seven
frozen procedures with verification on and off. The 12 stations, three
changes, five sizes and five requests give 900 trials per setting, with
33 distinct post-failure states. For the one-counterexample procedure,
verification corrected five diagnoses, changing all five cargo choices.
Total time rose from 23,090 to 29,690 world ticks.

The deep procedure got 900 diagnoses right and took 24,000 ticks.
One fully rested reference lift produced the same cargo choices in
22,200 ticks but only 600 correct diagnoses. The binary cargo choice
does not require distinguishing temporary failure from extra weight.
The [chat tests](../tools/test_episode_chat.py) separately check
learning, reversed lesson order, restart and rollback.

```sh
./build.sh examples/native/episodecheck.pi out/episodecheck
python3 tools/test_episode_transfer.py out/episodecheck
./build.sh examples/native/chat.pi out/pi-chat
python3 tools/test_episode_chat.py out/pi-chat
```

## Continue working in the same world

Start `./pi` on Linux or `.\pi.cmd` on Windows. In a fresh profile, try

```text
Body episode 2 1 3
Body route 1 6 2
Why?
Body route 4 6 2
Why?
Checkpoint Pi
```

Pi lifted a crate twice, then lost strength. It knows its current rested
limit is somewhere from one through five. The first order asks for one
lift of up to six units. A test costs two cargo units, so Pi skips the
test and lifts one unit. The next order has four jobs at the same price.
A three-unit test now pays in expectation. It succeeds, and Pi lifts
three units for the first job. The test itself earns no cargo.

Quit and relaunch Pi. The next commands use the same pose, energy,
fatigue, heat, clock, learned instrument and outstanding work.

```text
Body continue
Body finish
Body route trace
Body trace
```

All four jobs together lift 12 units and cost two in tests. Try
`Rollback Pi` followed by `Body finish` to repeat the remaining jobs at
once. Both paths produce identical frames. A new order reuses the
current strength bounds. `Body memory` describes the separate calibration
record. Use `Body route` and `Why?` for the current work.

| Command | Effect |
| --- | --- |
| `Body route COUNT LOAD PRICE` | Start a route after a pending or completed lift experiment, or after another completed route. Perform the first delivery. COUNT is 1–12, LOAD is 2–6, PRICE is 0–99. |
| `Body continue` or `Body auto` | Perform one pending delivery. |
| `Body finish` | Complete every remaining job in the current order. |
| `Body route` or `Body route trace` | Inspect progress or the JSON report without moving. |
| `Body say PHRASE` | Use a [taught phrase](#give-a-learned-instruction) for one or more pending deliveries. |

Append `trace` to the route, continue or finish command to get JSON.
The report gives the initial and current bounds, each test weight
(`probe`, zero if skipped), result (one for success, zero for failure,
minus one for skipped), chosen cargo, lift outcome, cumulative world
tick and Softwell instructions per job. `cargo` counts successful lifts
at the station. `spent` counts test prices on this route. The physical
trace includes cleanup, rest, failed attempts and the original episode.

A route replaces the pending `Body next` decision. A manual move closes
automatic work. Starting another episode or a new scene replaces the
active scene. The [journal](../src/pi/routehistory.pi) stores order
inputs and progress alongside the original experiment. Reload replays
the guest and the body to reconstruct the evidence. Each delivery uses
a short motor command window on the continuing clock. The history holds
up to 48 jobs across orders and 64 subsequent manual actions. Strength
is fixed after the surprise. Work advances when commanded.

### When a test earns its cost

The [Softwell program](../src/pi/workpolicy.pi) receives a strength
interval, the request, the remaining job count and the test price.
The [controller](../src/pi/route.pi) derives the interval from
observations after the surprise. A failed lift of the original crate
alone cannot prove weakness. The guest gets no hidden strength or
change label.

Each possible rested strength is equally likely under this policy.
With five possibilities from one through five, a three-unit test
raises guaranteed cargo by two on three of the five outcomes. That
is worth 6/5 units for one job and 24/5 for four. Pi tries the smallest
weight with the greatest expected gain if its gain exceeds the price.
It can test once before each job. A successful test raises the lower
bound. An overload lowers the upper bound. The following delivery uses
the largest guaranteed weight up to the request. The decision rule
is supplied and values one test at a time. It does not optimize future
sequences of tests or learn a probability distribution.

The [native chat comparison](../tools/test_work_chat.py) starts from
five indistinguishable observations at station two, one for each
possible reduced strength. Each body gets four requests for six.
All three policies are scored at two units per test.

| Test policy | Cargo lifted | Tests | Net cargo | World ticks after diagnosis |
| --- | ---: | ---: | ---: | ---: |
| Never test | 20 | 0 | 20 | 75 |
| Test whenever informative | 55 | 12 | 31 | 148 |
| Compare benefit with price | 44 | 5 | 34 | 106 |

In the two weakest worlds the priced policy earned two units each,
compared with four each without testing. These are five deterministic
cases. The [policy test](../tools/test_work_policy.py) additionally
checks all 126,000 valid guest inputs against an independent enumeration.
Its larger comparison uses ideal rested outcomes and excludes elapsed
time and fatigue.

### Give a learned instruction

Teach a small vocabulary and two ways to ask for repetition.

```text
Teach language entrega => continue
Teach language espera => wait
Teach language entrega dos veces => continue continue
Teach language espera dos veces => wait wait
Teach language 運ぶ => continue
Teach language 待つ => wait
Teach language 二回 運ぶ => continue continue
Teach language 二回 待つ => wait wait
```

After restart, try two combinations missing from the lessons.

```text
Body episode 2 0 1
Body route 6 6 3
Interpret 運ぶ dos veces
Body say 運ぶ dos veces
Body say 二回 entrega
Body say entrega
Body route trace
```

`Interpret` returns `continue continue` without movement. The three
`Body say` commands finish the five remaining deliveries. `Body say`,
`Body plan` and `Body act` use the [same interpretation](../src/pi/tasklanguage.pi).
If a phrase also names a walk, or its translation can itself be translated,
the route stays put. The [delivery check](../src/pi/routetongue.pi) accepts
only a sequence of 1–12 `continue` tokens that fits the order.
Unsupported actions and excess work leave the whole route untouched.
Teaching a correction changes future requests. Replay preserves past
movements independently of later interpretations.

The [language tests](../tools/test_route_tongue.py) also teach a literal
`for i in range(2):` pattern with two example calls. Pi applies the pattern
to a new call, `deliver()`, and abstains on an unseen `range(3):`.
Tongue uses whitespace-separated words. It never runs the input as code.
These demonstrations establish limited composition, without establishing
fluency or a Python interpreter.

## Learn words by walking

Start `./pi` on Linux or `.\pi.cmd` on Windows. In a fresh profile, show
Pi two movements. Assign a pair of unfamiliar words to each completed walk.

```text
Body episode 4 0 1
Body visit 6
Body teach sava nera
Body visit 3
Body teach tala miro
Body interpret miro nera
```

Pi saw a two-step walk to the right and a three-step walk to the left.
It has two possible readings of `miro nera`. It asks whether to move left
two or right three, suggesting a visit to station 1 or 6. It stays at
station 3. Give a third demonstration using a different pair.

```text
Body visit 6
Body teach sava tala
Checkpoint Pi
```

Close Pi and restart it. Then try

```text
Interpret miro nera
Why?
Body follow miro nera
Body stations trace
Body trace
```

The new walk connects the earlier demonstrations. Both walks with
`sava` went right, but one was two steps and the other was three.
So `sava` names the direction, `nera` names two steps, and `tala`
names three. The second walk establishes that `miro` means left.
Pi can now interpret a phrase it never heard during training. It
walks from 6 to 4, one step at a time, and lifts a new crate.

Try the same words in reverse order from a new starting point.

```text
Body episode 9 1 3
Body current 3
Body follow nera miro
Body route 4 6 2
Body finish
Body current 3
Body visit 8
```

The words survive the new episode. The change in strength means the
first visit to station 7 uses a single unit. During the order, a rested
test establishes that three units are possible. The next visit uses
three. The earlier calibration remains available through `Body predict`.

| Command | Behavior |
| --- | --- |
| `Body visit N` | Walk to a different station from 1 to 12. Lift a new load at the confirmed lower bound of the current strength interval. |
| `Body teach A B` | Name the most recent direct visit once. An intervening delivery or manual movement ends that opportunity. An inferred trip cannot teach itself. |
| `Interpret A B` | Consult ordinary language lessons first. If no translation is available, try the grounded walking vocabulary. No movement. |
| `Body interpret A B` | Ask for an interpretation at the current station. If two readings fit, Pi asks for another demonstration. |
| `Body follow A B` | Use the grounded reading to walk and lift. Unknown, ambiguous or out-of-range requests leave the body unchanged. |
| `Body stations` | Review the current station and the saved demonstrations. |
| `Body current N` | Check what the active episode establishes about lifting N units after resting. Use `Why?` to read the bounds. |

Append `trace` to visit, teach, follow or stations for the same JSON view.
It includes current bounds, observed endpoints, actual loads, the ten
Softwell instructions per visit and the tick when each lift ended.
The direction codes are 1 for left and 2 for right. The earlier
`Body say` command remains restricted to continuing an existing order.

### How the words and world persist

The [learner](../src/pi/stationlanguage.pi) assumes a two-word grammar.
One word names a direction and the other a distance. Each word has one
stable meaning. It considers either order for each demonstration. Words
that appear together must have opposite roles. Seeing the same word with
different distances or directions eliminates incompatible assignments.
Pi acts only when every compatible reading of the pair yields the same
movement. Even a wall that rules out one destination cannot settle the
meaning of the phrase.

The [Softwell program](../src/pi/stationpolicy.pi) computes the target
and checks the station boundaries. The [simulator](../src/pi/routeworld.pi)
lowers and releases the old crate, retracts the arms, walks, rests as
needed, reaches and lifts. Each new station presents one load. A crate
blocks its cell, so on a return trip the destination presents the load
after Pi has walked past that cell. After [naming a crate](#find-a-crate-after-it-moves),
its shell keeps a mark across visits. The shell stays behind when Pi walks. The body retains its energy, fatigue,
temperature, pose and clock across visits and orders.

A live episode allows 12 visits in addition to 48 deliveries. Finish an
open order before traveling. Travel replaces a pending single `Body next`
choice. Manual movement closes automatic work. Across episodes, the body
keeps up to 32 distinct pairs of words, each word up to 48 bytes, alongside
the recorded sequence of adjacent positions. Contradictions and duplicate
pairs leave the previous vocabulary intact. [Replay](../src/pi/routehistory.pi)
checks the positions against the current episode and resolves each
inferred trip with the vocabulary that existed at that time. Existing
profiles upgrade when a walk is first named. A checkpoint includes the
lessons and body together.

The [managed chat tests](../tools/test_station_chat.py) compare the
complete frame history after an inferred walk with a direct visit from
the same checkpoint. They also combine `derecha dos`, `三 左` and `derecha 三`
to infer `左 dos` without a translation table. The [transfer tests](../tools/test_station_transfer.py)
enumerate 2,325 small lesson sets, 264 direction and boundary decisions
and 576 physical visits. The vocabulary exercise tests a limited grammar.
It does not establish general competence in either language.

## Find a crate after it moves

Can Pi tell the difference between remembering where a crate was and
knowing where it is now? Try two searches from the same checkpoint.
Start `./pi` or `.\pi.cmd` in a fresh profile.

```text
Body episode 2 0 1
Body call luna
Body visit 4
Body call sol
Body find luna
Body verb busca luna
Body visit 11
Body where sol
Checkpoint Pi
```

Pi knows two crates by touch. It felt mark 3 on *luna* at station 2
and mark 6 on *sol* at station 4. Both weigh six units on this trip.
After Pi found *luna*, the familiar noun in *busca luna* left *busca*
as the new word for searching.

Close Pi, restart and give it a combination you never demonstrated.

```text
Interpret busca sol
Why?
Body do busca sol
Body objects trace
```

Pi reads *find sol*, explains which search it learned from and walks
from 11 to 4. Now roll back, exchange the two crates outside its view
and ask again. The exchange is a simulator command.

```text
Rollback Pi
Body swap 2 4
Body where sol
Body do busca sol
Why?
Body objects trace
Body stations trace
```

Pi still remembers station 4. When it reaches that station it feels
mark 3 instead of 6. The last place it touched mark 3 was station 2,
so it checks there next. Only contact with mark 6 confirms the find.
A third crate could have moved too, so this clue can be wrong.

| Command | Behavior |
| --- | --- |
| `Body call luna` | Name the crate in contact during a lift episode. The first name turns on tracking. Several words can name the same mark. |
| `Body where luna` | Recall the last observed station. If another crate displaced it, report uncertainty and any clue. |
| `Body swap 2 4` | Exchange two crates more than four cells from the body's position, up to 32 times per episode. No time passes and Pi receives no new reading. |
| `Body find luna` | Look for a named mark in the active episode. Each stop uses one ordinary visit, including the lift. |
| `Body verb busca luna` | Label a completed direct search that required travel. Use the demonstrated noun and one new word, in either order. |
| `Body do sol busca` | Use the search word with a known noun. An inferred search cannot teach itself a verb or a walking phrase. |
| `Body objects trace` | Inspect remembered marks by station, clues by mark, names, verbs and the current episode's observations. Each observation gives the tick, station and mark. Zero means unknown. Omit `trace` for a summary. |

A station presents a reusable shell with a permanent mark. Work can
change the load inside it. The body still handles one crate at a time.
Pi does not carry the shell while walking. The [world](../src/pi/objectworld.pi)
keeps the layout separate from the observations given to search.
A visit, a learned walk or a search updates memory on contact. Mere
proximity does not reveal a mark. The [search](../src/pi/objectchat.pi)
uses the last observed station and can [learn when to follow a clue](#learn-when-to-trust-a-clue).
Ties between equally near stations favor lower numbers. Finish pending
orders first. When the 12 visits run out, the search stops. Start a
new episode and ask again to use the surviving evidence.

[Memory](../src/pi/objecthistory.pi) keeps 32 crate names and 16 words
for the supplied search action, each up to 48 bytes. The learner can
associate new words with the action and its target. It does not invent
the action or infer general grammar. Plain `Interpret` consults taught
translations, walking phrases and search phrases in that order. It
never moves the body. Use `Body follow` for a walk and `Body do` for a search.

The first successful name upgrades the existing body journal. Replay
checks the active episode against contact frames and recomputes each
search choice. On a new episode, Pi keeps a compact snapshot of the
layout, observations, clues and vocabulary. Earlier movement histories
are available through saved checkpoints. A rollback restores both what
changed in the world and what Pi had learned about it.

### When a clue helps

The [paired test](../tools/test_object_transfer.py) compares the same
search with and without using the replacement's previous station. Each
search starts away from two known crates. These totals include every
placement that allows the exchange outside the four-cell sensor range.
Each policy found every target with a fresh visit budget.

| Hidden change | Searches | Visits without clue | Visits with clue | Strides without clue | Strides with clue |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two crates exchange places | 246 | 1,422 | 492 | 3,572 | 2,380 |
| Three crates rotate | 978 | 5,793 | 6,159 | 14,594 | 16,674 |

These are planner and contact counts. They exclude setup, lifting and
recovery. The clue saves visits in the two-crate case and adds visits
when a third crate takes the target elsewhere. The [chat tests](../tools/test_object_chat.py)
and [language tests](../tools/test_object_language.py) separately run the
physical controller, check motor frames, change strength and verify
restart and rollback.

## Learn when to trust a clue

What happens if a useful clue keeps sending Pi the wrong way? In a
fresh profile, name one crate, visit another, then demonstrate a search.

```text
Body episode 2 0 1
Body call luna
Body visit 6
Body find luna
Body verb busca luna
Body episode 12 0 1
```

Now move three crates outside Pi's view. At station 2 it will touch the
crate that used to be at 6. That suggests looking at 6, but *luna* has
moved again, to 1. Run the following block **twice**. The last six lines
restore the layout and refresh the two locations for the next trial.
They leave the results of the search in memory.

```text
Body swap 2 6
Body swap 6 1
Body find luna
Why?
Body trust
Body episode 12 0 1
Body swap 6 1
Body swap 2 6
Body visit 6
Body visit 2
Body episode 12 0 1
```

Close and reopen Pi. Repeat the same hidden change and use the learned
verb this time.

```text
Body swap 2 6
Body swap 6 1
Body do busca luna
Why?
Body trust trace
Body stations trace
```

The first two searches each visited 2, 6, 5, 4, 3 and 1. The third
visited 2 and 1. All started at station 12 with the same body and load.
The numbers below come from the simulated clock during each search.
The final two rows show a reversal. Reset the layout again, then exchange
only stations 2 and 6 for each search. Now the clue is right.

| Trial | Hidden change | Stations visited | Strides | Ticks |
| --- | --- | --- | ---: | ---: |
| 1 | Rotation | 2 → 6 → 5 → 4 → 3 → 1 | 19 | 61 |
| 2 | Rotation | 2 → 6 → 5 → 4 → 3 → 1 | 19 | 61 |
| 3 | Rotation | 2 → 1 | 11 | 25 |
| 4 | Swap | 2 → 1 → 3 → 4 → 5 → 6 | 16 | 58 |
| 5 | Swap | 2 → 6 | 14 | 28 |

### How a search changes the next one

Pi still checks a remembered location first. If it encounters a replacement
with a known former location, it has a clue. On the first such occasion Pi
follows the clue. Later it compares two routes. One starts at the proposed
station, then takes the nearest unchecked station at every step. The other
starts with the nearest unchecked station and follows the same rule.

The [planner](../src/pi/trustpolicy.pi) uses the last eight resolved clues
across named crates. With *h* hits among *n* results it estimates the
chance of a correct clue as `(2h + 1) / (2n + 2)`. It spreads the remaining
probability equally among other unchecked stations. If only the proposed
station remains, it gets all the weight. The [Softwell guest](../src/pi/trustguest.pi)
compares the estimated chance of missing the target before visits run out.
A tie goes to the lower estimated cost. For a configured map, Pi uses
the step prices observed with the current pack and the measured handling
cost of the last completed visit. It weights each leg by the chance that
the crate still needs to be found. If either route lacks a needed price
or the handling cost is unknown, **both** use seven units per stop plus
one per stride. The default world and older `plan` records also use
this distance estimate. New `energy` records replay only readings from
completed visits before the choice. Rest and future changes of load
can still make the estimate wrong.

For example, after one failed clue, Pi walked from station 8 to 1 with
pack 3 on a ridge. It chose the nearby route over the clue at station 12.
With two hidden swaps, measured search energy fell from 353 to 80.
With a single swap, the clue was right and energy rose from 138 to 291.
Both routes succeeded in both layouts. The same observations preceded
both decisions. The [search tests](../tools/test_search_energy.py)
compare route scores with an independent calculation from sensor readings.

A search scores the clue once, at the first decisive contact. Feeling
the wrong mark at the proposed station or finding the target elsewhere
counts as a miss. Touching the target at the proposed station counts as
a hit. Running out of visits before either test leaves the clue unresolved.
Commands that change the hidden layout supply no feedback. A search keeps
its chosen route until it succeeds or runs out of visits.

`Body trust` summarizes the results. `Body trust trace` gives the ordered
samples as `[wanted mark, proposed station, station touched, mark felt]`.
The `last` field describes the most recent clue decision in this episode,
including the evidence counts **before** the choice, both candidate paths,
weighted miss and cost totals, and any later contact that settled the
question. Compare the totals within that decision. They use a common
integer scale and are not clock ticks. Use `Body stations trace` for the
actual stops. `Why?` after a search explains its choices. Ask
`Why did you choose that route?` after reopening the same episode
to see the decision and the later contact that confirmed or disproved
the clue. The native self-check gives the same explanation.

[Replay](../src/pi/trusthistory.pi) rebuilds the active search history
from observations. Earlier journal versions still load. The first new
search involving travel upgrades the record to version 5. Old searches
keep their original routes and add no retrospective evidence. A new
episode retains the eight most recent results. A checkpoint and rollback
include the evidence, body and world together.

### Compare against fixed searches

Build the native comparison program and run the [paired benchmark](../tools/benchmark_search_trust.py).
Use `build.cmd` and `out/trustcheck.exe` on Windows.

```sh
sh build.sh examples/native/trustcheck.pi out/trustcheck
python3 tools/benchmark_search_trust.py out/trustcheck --seeds 16
```

Each row covers 3,936 searches across 16 seeds starting at 20261212.
Each stream starts with empty memory. The 246 distinct combinations of
observer, old location and clue each occur once per stream. Every policy
faces the same hidden change. For rotations a third station is sampled
outside the field of view. Blocks switch between swaps and rotations every
24 searches. The shuffled stream contains equal numbers of each.

With 12 visits every policy found every target. The table gives total
planner cost, including the initial trip to the remembered station.
The benchmark simulates contacts and counts steps, excluding setup,
lifting and recovery. The [managed tests](../tools/test_trust_chat.py)
separately exercise actual movement, delayed feedback and transfer to
another noun and a weaker body.

| Changes | Always clue first | Always nearest first | Learned choice |
| --- | ---: | ---: | ---: |
| Swaps | 93,184 | 216,416 | 93,184 |
| Rotations | 236,413 | 217,231 | 217,100 |
| Blocks | 162,182 | 217,116 | 159,277 |
| Shuffled | 163,341 | 216,762 | 162,611 |

With three visits, finding the crate is the main concern. These are
**missed targets**, including searches that ran out of visits before
testing the clue.

| Changes | Always clue first | Always nearest first | Learned choice |
| --- | ---: | ---: | ---: |
| Swaps | 0 | 2,544 | 0 |
| Rotations | 2,937 | 2,559 | 2,588 |
| Blocks | 1,416 | 2,549 | 1,492 |
| Shuffled | 1,455 | 2,559 | 1,458 |

The learner can be slow to notice a change. With three visits in blocks
it missed 76 more targets than the original policy. Of those 3,936
searches, 710 ended without a decisive contact. The recent results can
therefore be a biased sample of all clues.

## Five capabilities and the next tests

| Capability | First working version | Next evidence to require |
| --- | --- | --- |
| Movement | [Alternating feet, knees, trunk, coupled arms and grip](../src/pi/bodyworld.pi) on a line | Reach different objects with independent hands and maintain balance on unfamiliar terrain. |
| Senses | Four-cell visibility, directional sound, contact, pressure and joint position | Find an occluded object with misleading cues and report uncertainty when evidence conflicts. |
| Physiology | Energy, heat, fatigue, balance and causal recovery from an undifferentiated failure | Detect gradual changes and learn the recovery horizon from raw episodes rather than supplied records. |
| Control | [A fixed feedback program](../src/pi/bodymotor.pi) on the Softwell virtual CPU | Learn a new movement strategy and outperform this controller on held-out tasks with the same action budget. |
| Continuity and language | [Replayable experiences](../src/pi/bodymemory.pi), named crates, learned search words and walk commands | Recognize a change when a short search leaves clues unresolved. |

**Next experiment.** Vary the initial lifting limit and recovery law.
Test whether the learned instrument can tell when its measurements no
longer apply. Score wrong predictions, abstentions and all physical actions,
including object exchanges. Test gradual strength changes separately.

This is a discrete model of one activity. It has no access to real sensors
or actuators. It does not model a complete human body. A persistent record of
experience provides no evidence of subjective awareness or a soul.

## What the tests establish

The [learner](../src/pi/bodymind.pi) assumes a fixed threshold for a rested
body during each calibration. It selects a load between the remaining bounds. Only observed effort
and the outcome of a rested attempt can narrow them. Neither the motor policy
nor the update rule receives the world's hidden strength. The chat body starts
at strength six. The [benchmark](../examples/native/bodycheck.pi) varies it.

- Across 12 strengths, 12 loads and 12 stations the controller completes
  all 1,728 fresh attempts with the expected lift or overload.
- Finding all 12 limits takes 46 attempts versus 89 testing from lightest
  upward. Ascending search is faster for the two weakest bodies.
- Before testing, Pi commits to 12 predictions for each body. All 144 agree
  with the outcomes at new load and station combinations. In 98 cases that
  body had never tried the load. This tests transfer within the same physics.
- The [adaptation test](../tools/test_body_adapt.py) runs all 132 changes and
  12 unchanged pairs under each of two station schedules. Pi gets all 3,456
  follow-up predictions right. Keeping the old limit gives 1,144 errors.
  No unchanged control changes its estimate. All changed cases take at most
  seven trials. Separate controls check fatigue and a one-off contradiction.
- Across the 132 changes on one schedule, search after confirmation costs
  400 trials and 161 overloads. Midpoint search takes 397 trials and 165
  overloads. The benefit under the chosen cost is small.
- The [batch test](../tools/test_body_work.py) checks all 576 combinations
  of 12 strengths and 48 totals. Pi takes 1,323 rests versus 1,494 with full
  crates first. An independent enumeration of every minimum-lift packing
  finds no better rest count under these discrete rules.
- The [causal fatigue test](../tools/test_body_fatigue.py) runs 342 policy
  comparisons. It replays every reported lift and rest, verifies exact cargo
  totals, and tests that hidden worlds cannot change a decision before their
  visible outcomes diverge.

Run `./test.sh` or `test.cmd` for the mechanics, controller, independent
[transfer checks](../tools/test_body_transfer.py), chat and replay tests.
Ordinary automatic attempts allow 24 actions and 32 virtual CPU instructions
per decision. The profile keeps up to 64 actions in a basic scene, the first
rested trial per load and 32 labels. [Routes](#continue-working-in-the-same-world)
extend the timeline with replayable deliveries. On reload, Pi verifies the checksum and replays
the actions to recover its bounds. `Checkpoint Pi` and `Rollback Pi` include
this record along with the rest of a managed profile.
