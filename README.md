# Pi

Pi is an experimental AI that learns on its own, in its own self-hosting programming language. It searches for small programs that explain what it sees, compresses what it learns into reusable words, and verifies everything exactly against held-out examples. It has no teacher, no borrowed language-model brain, and no reward system — only hard exact-verification gates and lexicographic solve / effort / size criteria, so it cannot fool itself by maximising a score.

Pi is one AI: one profile (`.pi-profile/`), one session (talk → learn → sleep → improve → investigate → report), one shared judge, and background jobs. The shared chat handler and its learning, planning, and memory modules live in [src/pi](src/pi). The native entry points in `examples/native/` also use these modules.

Softwell is Pi's machine. Pi's programs are the VM instructions; a language model is only one kind of program that can run on it, not its purpose. Pi drives its own modeled chip from chat — `check the chip`, `run chipworld`, `run the chip search` — and the machine runs on the user's own devices only, with no donors and no pooled nodes.

## How the pieces fit

| Component | Role |
| --- | --- |
| [Heed](examples/native/heed.pi) and [Mind](src/pi/mindcore.pi) | Heed learns from lessons and chooses questions. Mind represents and evaluates the programs that explain those lessons. |
| [Softwell](softwell/README.md) | Pi's machine: a virtual vCPU, vGPU, vNPU, vRAM and vSSD on Pi's own modeled chip (512 MiB RAM, 1 GiB SSD, 16 KiB TMEM, 32-byte bus, 256 SMs). It models execution and data movement on a shared clock. Pi drives it from chat: `check the chip`, `run chipworld`, `run the chip search`. No physical GPU backend, no donors. The tensor path runs a real transformer on it as software — a full SmolLM-135M forward pass, verified against torch, decoding at 297 ms/token against torch's 581. On top of it, the system layer provides a filesystem on the vSSD, a verifier-gated package manager, and a scheduler that runs the day/night loop as the OS. |
| [Compiler](examples/pic.pi) and [runtime](examples/native/rt.pi) | The compiler builds native x64 executables for Linux and Windows, including itself — and it also targets Softwell (`pic SRC OUT softwell`), so Pi programs compile to the machine's own instruction set. The runtime supplies text, collections, exact integers, files, and region-based memory management. |

## Pi as one AI

One entry point (`./pi`), one session = one Pi day, one memory, one library, one genome, one profile. Chat phrases run the organs that used to be standalone programs: `live a day`, `sleep`, `improve yourself`, `run the frontier check`, `grow the language`, `run a population`, `check yourself`, `what did you learn?`, `what's running?`. Slow work runs as background jobs and reports into `pi_report.txt`.

The locked test — 15 tasks outside the repo — is read only by the frontier check after selection, never by learning, and never printed. It is the untainted judge of whether Pi actually got better.

## Where Pi stands — measured

Measured 2026-12-06, on the locked test and held-out tasks. No hype, no projections.

| Measure | Result |
| --- | --- |
| Locked test | **13/15** (time 3/5) |
| Validation | **25/28** (lists 3/6) |
| Frontier | **12/15** (time 4/5) |
| Life, never-practised | **48/49** with Pi's words, 39/49 without |
| Suite | ALL PASS, 58 programs |

Composition is the open bottleneck: Pi's unseen tasks compose two practice shapes, and no single transported program solves them. Analogy transfer scored 0/49; primitive invention from failures found 0 residuals. Const-difference harvesting moved locked 12/15 → 13/15 — the first locked move from Pi noticing something in its own data.

The [Mind service layer](src/pi/minddriver.pi) has since landed in [#45](https://github.com/Doughboyfressh/CJ3/pull/45). The measurements above predate that merge. See the [roadmap](#roadmap-for-a-self-improving-pi) for the proposed experiments.

An earlier experiment plugged a foreign language model in as a chat brain on Pi's own engine; that was a separate experiment, not Pi's brain. Pi's brain is Mind: it learns by brute-force search over small programs, verified exactly. The native learning path uses examples, program search, and feedback. For the learning design and language reference, see [BRAIN.md](BRAIN.md) and [LANGUAGE.md](LANGUAGE.md).

Two other experiments approach language learning differently. Tongue induces readable rules from example sentences and evaluates them on SCAN. Langgrow uses compile failures to propose grammar changes and tests them before promoting a new compiler seed. [Tongue](examples/native/tongue.pi) · [Langgrow](examples/native/langgrow.pi)

## Eating language models

Pi eats other AIs piece by piece: one circuit, one skill, one fact family at a time, each absorbed as a verified program in Pi's own language, compounding in a library. Most of a model's weights — noise, redundancy, fluency, style, its mistakes — do not matter. What matters, ranked: reasoning circuits first, skills second, factual knowledge as retrievable data third.

Warm eating (from behaviour) is verified exactly. A tiny transformer donor grokked mod-113 to 100% test; induction found `((a + b) % 113)`, 5 nodes, 100% on held-out inputs, and all nulls were rejected. Scaled to one 2-layer, 115,121-parameter model trained on four behaviours at once: copy-first → `a`, copy-last → `b`, add-mod → `((a + b) % 113)`, facts → a 20-entry table — all four exact on held-out inputs. Three programs (7 nodes) plus the table reproduce 38,327 behaviour-table entries.

Cold eating (from the weights alone, of a gradient-trained model) is still open, but round 7 is the first cold eating of a real pretrained model — on one slice. Round 4 built the first composition donor ever and produced the first cold eating result: a network whose weights are generated by a small program is eaten cold, the modulus read straight off the weights, the rebuilt network verified at 100% on all 12,769 pairs — proof of the edible-by-construction thesis, not a solution for gradient-trained models. Round 5's probe-oracle found the composed program exactly on all 1,442,897 triples, but flat warm eating found the same thing, so the intermediate was not load-bearing. Round 6 showed interventions audit a proposed program but do not discover one. Round 7, on SmolLM-135M: the probe decoded the last number from layer 5 at 100% held-out, and the eaten program `(last + 1)` verified 62/62 against the model and the truth on the next-number slice; the by-10 slice failed, the probe scoring 56/61 with all 5 errors in the hundreds digit. The sharpest block now is probe generalisation: the probe held out at 1.0 but scored 0.92–0.97 on verification inputs, and exact synthesis has zero tolerance for the errors. The probe-oracle uses a forward pass, so strict weights-only cold eating is not what this tests.

The eating prototypes live in [research/eating/](research/eating/) — code, reports, and verify data for every round (files over 50 MB are excluded and reproducible from the scripts; see that directory's README). This section is the measured record of what they found.

## Current research

The Softwell tensor, system and Mind service layers are on main. Open research includes the learnability gate, eating language models and the experiments below. Novel composition is paused and replay-dreaming is merged. The `pi/neural-list-router` branch holds earlier Heed research. Its repair driver lives in `tools/` on main.

## Roadmap for a self-improving Pi

**Can Pi discover a better way to learn, test it independently, and use it to solve the next unfamiliar problem?** This is the research goal. The [measurements above](#where-pi-stands--measured) describe what has worked so far. The proposals below are hypotheses, including the equations. Passing one experiment establishes only the ability it tests.

Keep one Pi. [Mind](src/pi/mindcore.pi) learns and reuses programs. [Softwell](softwell/README.md) supplies the machine for memory, scheduling and experiments. The [Mind driver](src/pi/minddriver.pi) already runs the day and night cycle with saved state. Chat should use discoveries from that same cycle and tell the user which evidence supports them.

### Eight stages and their tests

| Stage | What Pi should learn to do | What would count as progress |
| --- | --- | --- |
| 1. Evolving neurons | Give a unit local state, memory, a function, a learning rule and connections. Let it split, specialize, merge and eventually propose new functions. | Beat a shared unit on unseen, mixed observations. When specialization stops helping, merge and recover the simpler behavior. Verify the result after restart. |
| 2. Expandable mathematics | When apparently identical situations produce conflicting outcomes, propose a measurable distinction. Add it to the representation and retire it when redundant. | Resolve new cases using the distinction, transfer it to another task and lose that benefit when it is removed. Reject a shuffled feature. |
| 3. Executable knowledge | Turn verified discoveries into named Pi operations with examples, scope and dependencies. Compose those operations into new programs. | Solve a held-out combination of skills under the same search budget. Compare against a run without the new operation. |
| 4. Autonomous curiosity | Notice a gap during an ordinary request, keep competing explanations and choose a useful, affordable experiment. | With no investigation command, gather a missing observation in an authorized environment, finish the original request and reuse the result later. |
| 5. Internal simulation | Generate practice worlds, alternative laws, plans and counterexamples. Keep imagined outcomes separate from observations. | Predict the consequences of an unseen intervention before observing it. Revise a wrong model when the real observation arrives. |
| 6. Algorithm invention | Write candidate search, memory and learning procedures in Pi. Compare them with the existing procedure under equal limits. | A newly generated procedure improves learning on fresh task families beyond what tuning existing settings achieves. |
| 7. Recursive self-improvement | Let a verified learning procedure propose a further improvement, including changes to how units connect. Keep versioned state and a way back. | A second generation improves on independent tasks, preserves earlier capabilities and passes a rollback test. |
| 8. Unified cognition | Use one memory and one chain of evidence across language, perception, planning, reasoning, imagination and action. | Start in chat, discover a missing rule, verify and save it, then apply it in a different conversation and domain after restart. |

### Proposed mathematics

Implementation checkpoint: [architecture continuation](ARCHITECTURE_PROGRESS.md).
Ordinary numeric demonstrations now drive bounded compound/conditional program
discovery, persistent reuse, clarification, and hypothetical execution through
the existing chat profile and Mind evaluator/verifier. Compatible local
simulated instruments can supply missing observations automatically. Verified
discoveries feed the real nightly learning gate, and supported nightly words
return to chat as candidates for new compound rules. The checkpoint maps
each stage to implemented mechanisms and remaining research gates; the entire
research roadmap is not yet achieved.

Verified discoveries also seed bounded synthesis of arithmetic inverse
routines. Once promoted, these routines help learn new constants and nested
rules from observations. Pi can then use two verified lessons to synthesize
a procedure for fitting two unknown integer coefficients. For example,
it can learn `17*a - 11*b` from six observations and explain which two
it used to recover the coefficients. If a later problem needs three or four
coefficients, Pi can try new solver connections using a verified lesson
from the previous generation. Say `Search procedures` to inspect the solver or
`Rollback search` to restore their prior discovery/replay checkpoint. The
[checkpoint](ARCHITECTURE_PROGRESS.md#generated-learning-procedures) records
five tested generations, fresh-family checks, and the limits of this result.

`Sleep` now reloads verified episodes from the active profile. The Softwell
driver uses the same restoration checks, retaining programs, attempt/success
counts, age and retrieval history. Current tasks and observations can reject
stale memories. Host checkpoint writes stage and verify each file before
replacement. See [restart behavior and limits](ARCHITECTURE_PROGRESS.md#verified-memory-across-restart).

The `./pi` launcher now coordinates a complete profile checkpoint. Say
`Checkpoint Pi` to keep a rollback point, `Checkpoint status` to inspect it,
or `Rollback Pi` to restore it. Full rollback also rewinds observations,
facts, notes, learned procedures, and saved machine images to that point.
The narrower `Rollback search` command continues to retain observations.
Normal turns checkpoint automatically when no background writer is active;
closing chat waits for its learning jobs before publishing the final state.
`Sleep` retains the learning schedule across runs. In managed chat,
`run program mindsvc` keeps its Softwell image in the same profile and
checkpoint. See [coordinated recovery](ARCHITECTURE_PROGRESS.md#coordinated-profile-checkpoints).

A candidate neuron is $N_i=(S_i,M_i,F_i,L_i,C_i)$, with state, memory, executable function, learning rule and connections. A change to any component is a proposal. Start with a fixed update rule so the effect of changing the connections can be measured separately.

**Representation.** Extend the current representation by one feature, $S_{t+1}=S_t \oplus \phi^*$. Rank candidate features by

$$
\phi^* = \arg\max_{\phi} \frac{\Delta P + \alpha \Delta R + \beta \Delta T}{1 + \lambda K(\phi)}.
$$

Here the deltas are gains in prediction, reasoning and transfer over the unchanged representation. $K$ measures the cost of computing and storing the feature. For example, a count can change when an item arrives even though it was promised earlier. Can Pi discover which event matters from observations alone?

**Knowledge.** Grow the executable vocabulary through $\mathcal F_{t+1}=\mathcal F_t \cup \operatorname{Verify}(\operatorname{Invent}(\mathcal F_t))$. Record where each operation works, the tests it passed and any counterexamples. Let new discoveries call earlier ones.

**Curiosity.** Rank experiments by $Q(a)=D(a)U(a)T(a)/(1+C(a))$. Estimate how much disagreement the observation would resolve, its usefulness for the pending goal, its likely reuse and its cost. Compare against random probes and the existing disagreement rule.

**Architecture.** A candidate priority is $J(A)=G(A)R(A)E(A)/(1+\lambda C(A))$, using generalization, retention, learning efficiency and resource cost. Define scales and weights on development data before comparing candidates. These rankings allocate experiments only. Acceptance still requires independent checks.

### First experiment and promotion rules

Start with the [shared prediction unit](#a-shared-recurrent-unit-for-checking-predictions). It observes surprises in both curve learning and goal planning. Can two specialists predict errors better than one shared unit? Predict before reading each outcome, compare both designs on the same stream, and keep the original unit available. Include streams with distinct behavior, identical behavior and a change halfway through. Measure prediction error, extra state, transitions and any change to chat decisions. A better error predictor alone does not establish better planning.

For every stage, run candidates in isolation with bounded resources. Keep the verifier and held-out answers outside the candidate's control. Check correctness, generalization, retained skills and cost against the prior version. Record failures, retain a rollback path and keep simulated evidence separate. Reserve fresh final tests for evaluation after selection.

The milestones are **learning knowledge**, **learning how to learn**, then **inventing and improving learning mechanisms**. Success at the first leaves the other two open.

## Start Pi

Run `./pi` for a conversation or `./pi ask "QUESTION"` for one turn.
On Windows use `pi.cmd`. The launcher uses Python 3 and builds the native
chat program on first use or after its dialogue sources change. Calling the launcher by its full path from another
directory uses the same checkout and profile. Both modes can teach and save
lessons. Each invocation starts a fresh conversation with the saved knowledge.

The first launch copies existing facts, notes, language and curve lessons,
research records, pending lesson questions, and neuron feedback from `out/`
into `.pi-profile/`. Rebuilding or removing the compiled binaries preserves
those files. Repair history is imported into the same profile on launch, including for an existing profile. Standalone experimental outputs still use
`out/`. To refresh the launcher binary after editing the sources, run
`./build.sh examples/native/chat.pi out/pi-chat` (Windows:
`build.cmd examples/native/chat.pi out/pi-chat.exe`).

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
stops the recheck. See [the architecture checkpoint](ARCHITECTURE_PROGRESS.md)
for the file format and measured limits.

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
answers at each step. See [the worked example](ARCHITECTURE_PROGRESS.md#transferring-a-repeating-coordinate)
to teach both tasks, inspect the shared formula with `Learned operations`
and try `Imagine: sort 11 crates with 7 shifts | set @position = 3` without
changing any observations.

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
[planning with discoveries](ARCHITECTURE_PROGRESS.md#planning-with-discoveries)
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

Chat uses Pi's native English fact and question grammar. Use `chat memory` with the same arguments as `heed memory` below to teach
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

The [prediction unit](src/pi/chatneuron.pi) tracks feedback from curves, planning, learned numeric programs and inventory. A single Softwell page holds five estimates, the last two errors for each source and 24 one-bit memory cells (296 bytes total). The profile journal stores tagged feedback. Untagged history and repair observations still train the shared estimate.

Pi can [learn a rule](src/pi/neuronrule.pi) for requesting an extra check during ordinary chat. It compares one or two recent errors with a one-bit memory updated by a binary function of the previous state and the incoming error. Each source supports six candidate updates. Pi fits a rule on 32 observations of the target task. Mind checks the response and any selected update on all four binary input combinations. Pi then freezes the rule for two further blocks of 16 observations. In each block it must predict at least 13 outcomes correctly, improve squared error over the existing predictors and identify more useful than unnecessary extra checks. Feedback delayed across another observation updates the history but stays out of rule fitting and scoring.

Pi can also [build a circuit](src/pi/neuroncircuit.pi) from three different feedback sources. It can learn a hidden function that combines two signals and passes its result to a third, or use one signal to select between two learned functions. One connection may read an earlier event or a recurrent memory cell. Every connection has to improve predictions on later observations when compared with leaving it out. The [circuit tests and limits](ARCHITECTURE_PROGRESS.md#learning-connections-between-three-feedback-sources) cover what Pi can currently learn.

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

To reproduce on Linux, run `./build.sh examples/native/chat.pi` then `python3 tools/test_neuron_evolution.py out/chat`. On Windows use `build.cmd examples\native\chat.pi` then `python tools\test_neuron_evolution.py out\chat.exe`. The [tests](tools/test_neuron_evolution.py) use temporary profiles. They also exercise live chat feedback, restart, rollback, partial logs and both decision paths.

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


## Quick start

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

Run `./test.sh` on Linux or `test.cmd` on Windows for the compiler self-build and golden-output checks. The build scripts also accept other Pi source files. The compiler supports cross-compilation with `pic SOURCE OUTPUT linux` and `pic SOURCE OUTPUT windows`.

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
| `seed/pic.exe`, `seed/pic` | the bootstrap compilers for Windows and Linux. The bundled seed is stale — run `./build.sh reseed` once the suite passes to refresh it; reseeding is a separate decision, not part of a normal build. |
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
