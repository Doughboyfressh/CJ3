# Pi research and roadmap

## How the pieces fit

| Component | Role |
| --- | --- |
| [Heed](../examples/native/heed.pi) and [Mind](../src/pi/mindcore.pi) | Heed learns from lessons and chooses questions. Mind represents and evaluates the programs that explain those lessons. |
| [Softwell](../softwell/README.md) | Pi's machine: a virtual vCPU, vGPU, vNPU, vRAM and vSSD on Pi's own modeled chip (512 MiB RAM, 1 GiB SSD, 16 KiB TMEM, 32-byte bus, 256 SMs). It models execution and data movement on a shared clock. Pi drives it from chat: `check the chip`, `run chipworld`, `run the chip search`. No physical GPU backend, no donors. The tensor path runs a real transformer on it as software — a full SmolLM-135M forward pass, verified against torch, decoding at 297 ms/token against torch's 581. On top of it, the system layer provides a filesystem on the vSSD, a verifier-gated package manager, and a scheduler that runs the day/night loop as the OS. |
| [Compiler](../examples/pic.pi) and [runtime](../examples/native/rt.pi) | The compiler builds native x64 executables for Linux and Windows, including itself — and it also targets Softwell (`pic SRC OUT softwell`), so Pi programs compile to the machine's own instruction set. The runtime supplies text, collections, exact integers, files, and region-based memory management. |

## Pi as one AI

One entry point (`./pi`), one session = one Pi day, one memory, one library, one genome, one profile. Chat phrases run the organs that used to be standalone programs: `live a day`, `sleep`, `improve yourself`, `run the frontier check`, `grow the language`, `run a population`, `check yourself`, `what did you learn?`, `what's running?`. Slow work runs as background jobs and reports into `pi_report.txt`.

The locked test — 15 tasks outside the repo — is read only by the frontier check after selection, never by learning, and never printed. It is the untainted judge of whether Pi actually got better.

## Five phases of embodied learning

Pi's current goal is to carry one lesson through five phases. The
[profile test](../tools/test_predictions.py) follows a prediction from
a conversation into a real measurement and a delivery decision. Each
phase has a separate test of what the experience changed.

| Phase | What Pi should be able to do | Test of the current implementation |
| --- | --- | --- |
| 1. [Unification](development.md#phase-1-decision-rules) | Reach the same decision from the same evidence across entry points. | A missing intermediate answer stops chat, planning and execution. [Callback tests](../tools/test_pi_calls.py) check indirect calls. Independent trials reconstruct their own lessons. |
| 2. Continuity | Recall what it predicted before the evidence changed. | A [restart, correction and rollback](../tools/test_profile_unity.py) leave the historical answer distinct from what the current rule supports. |
| 3. Autonomy | Choose what to check next with a limited measurement budget. | Before sleep, [curiosity](../src/pi/curiosity.pi) can check a forecast or one of its actual intermediate calls. A measurement can disprove the prediction. |
| 4. Complexity | Combine learned language, movement, terrain and cost in a plan. | [Route tests](../tools/test_shared_tasks.py) change the price of a path between preview and action and check that the whole trip stays within budget. |
| 5. Generalization | Recognize a familiar distinction in a new task with different input roles and outputs. | [Held-out questions](../tools/test_transfer_roles.py) use new names, thresholds, response parameters and examples. A competing interpretation must reopen the question. |

These are bounded capabilities. The local tests exercise small programs,
a twelve-station world and explicit examples. The external frontier test
remains separate. See [the worked example](shared-tasks.md#follow-one-calculation)
for a direct way to inspect Pi's evidence.

## Benchmark results

These results come from the December 6, 2026 evaluation on the locked test and held-out tasks.

| Measure | Result |
| --- | --- |
| Locked test | **13/15** (time 3/5) |
| Validation | **25/28** (lists 3/6) |
| Frontier | **12/15** (time 4/5) |
| Life, never-practised | **48/49** with Pi's words, 39/49 without |
| Suite | ALL PASS, 58 programs |

Composition is the open bottleneck: Pi's unseen tasks compose two practice shapes, and no single transported program solves them. Analogy transfer scored 0/49; primitive invention from failures found 0 residuals. Const-difference harvesting moved locked 12/15 → 13/15 — the first locked move from Pi noticing something in its own data.

The [Mind service layer](../src/pi/minddriver.pi) has since landed in [#45](https://github.com/Doughboyfressh/CJ3/pull/45). The measurements above predate that merge. See the [roadmap](#roadmap-for-a-self-improving-pi) for the proposed experiments.

An earlier experiment plugged a foreign language model in as a chat brain on Pi's own engine; that was a separate experiment, not Pi's brain. Pi's brain is Mind: it learns by brute-force search over small programs, verified exactly. The native learning path uses examples, program search, and feedback. For the learning design and language reference, see [BRAIN.md](../BRAIN.md) and [LANGUAGE.md](../LANGUAGE.md).

Two other experiments approach language learning differently. Tongue induces readable rules from example sentences and evaluates them on SCAN. Langgrow uses compile failures to propose grammar changes and tests them before promoting a new compiler seed. [Tongue](../examples/native/tongue.pi) · [Langgrow](../examples/native/langgrow.pi)

## Eating language models

The aim is to recover a useful rule that Pi can execute independently,
trace to a source and withdraw. The [experiments](../research/eating/)
test three ways of finding a candidate. Each establishes a result on
a particular domain.

| Evidence available during extraction | What the experiments showed |
| --- | --- |
| [Model outputs](../research/eating/pi-eat-weights-prototype/REPORT.md) | A two-layer model trained on four tasks yielded three short programs and a table covering 38,327 entries. These tasks were copying the first or last input, modular addition and retrieving 20 facts. |
| [Parameter arrays only](../research/eating/pi-eat-weights-novel-3/REPORT.md) | Reading the modulus from a deliberately constructed network reproduced all 12,769 pairs. A separate [intervention experiment](../research/eating/pi-cold-interventions/INTERVENTIONS.md) tested a trained modular system with a supplied boundary between two stages. Six of eight donors matched exactly. |
| [Activations and outputs](../research/eating/pi-eat-weights-novel-6/REPORT.md) | SmolLM-135M's hidden activations were recorded by running it. The [search](../research/eating/pi-eat-weights-novel-6/r7_cold2.py) fit `last + 1` using stored outputs. All 62 sequences with starts 0 through 61 matched. This range was selected after errors and the outputs used to fit the rule also served as the check. Counting by tens failed exact recovery. |

### Can Mind reuse the result?

The [controlled reuse experiment](../research/eating/pi-mind-reuse/)
pairs a recovered arithmetic word with a word Heed learned from examples.
With the same search budget, neither word alone solved the increment
composition. Both together solved all 972 inputs withheld from search.
Across four tasks designed around the recovered operation, the recovered
word alone solved three, both words solved four, and pairing Heed with an
incorrect word solved zero. On the separate list curriculum the score
stayed at 9 of 23.

The [managed profile test](../tools/test_model_word.py) checks the
source digest, coefficients and all 1,331 legal inputs before staging
the verified pair in a disposable profile. It reopens the saved library
and dormant mask after two runs. Mind finds the composition without a
caller enabling either word. The test checks all 1,000 triples, a
contradictory validation row, a decoy, a repeated input, and rollback.
It uses a frozen word and does not read a model checkpoint.

A separate practice test limits expressions to three nodes. Mind must
recover an increment and then compose two offset transformations to
square the list items. The test checks which words woke, which remained
dormant, and what survived a restart. The
[profile replay test](../tools/test_profile_unity.py) follows the
arithmetic composition through chat, both workers and a delivery.

## Current research

The Softwell tensor, system and Mind service layers are on main. Open research includes the learnability gate, eating language models and the experiments below. Novel composition is paused and replay-dreaming is merged. The `pi/neural-list-router` branch holds earlier Heed research. Its repair driver lives in `tools/` on main.

## Roadmap for a self-improving Pi

**Can Pi discover a better way to learn, test it independently, and use it to solve the next unfamiliar problem?** This is the research goal. The [measurements above](#benchmark-results) describe what has worked so far. The proposals below are hypotheses, including the equations. Passing one experiment establishes only the ability it tests.

Keep one Pi. [Mind](../src/pi/mindcore.pi) learns and reuses programs. [Softwell](../softwell/README.md) supplies the machine for memory, scheduling and experiments. The [Mind driver](../src/pi/minddriver.pi) already runs the day and night cycle with saved state. Chat should use discoveries from that same cycle and tell the user which evidence supports them.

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

Implementation checkpoint: [architecture continuation](../ARCHITECTURE_PROGRESS.md).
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
from the previous generation. Pi can also learn to fit one of several
competing rates and pass the remaining observations to an earlier solver.
Say `Search procedures` to inspect the solver or `Rollback search` to
restore the previous generation. The [architecture notes](../ARCHITECTURE_PROGRESS.md#learning-from-a-previous-solver)
cover eight successive generations, comparisons on new tasks and the
limits of this result.

A [cross-domain planning experiment](../ARCHITECTURE_PROGRESS.md#from-a-learned-quantity-to-an-action-plan)
uses a learned numeric rule to choose a sequence on a different
simulator after restart. Pi checks the effect against device readings
and can compare hypothetical costs using saved evidence. Settings
can come from the user. With a sequence meter, Pi can instead
[learn costs from action history](chat.md#learning-costs-from-action-history).
The [generated-device benchmark](../ARCHITECTURE_PROGRESS.md#independent-cost-benchmark)
compares fresh profiles, transfer from an earlier problem and a baseline
that sums isolated readings. This evaluation is separate from the locked test.

`Sleep` now reloads verified episodes from the active profile. The Softwell
driver uses the same restoration checks, retaining programs, attempt/success
counts, age and retrieval history. Current tasks and observations can reject
stale memories. Host checkpoint writes stage and verify each file before
replacement. See [restart behavior and limits](../ARCHITECTURE_PROGRESS.md#verified-memory-across-restart).

The `./pi` launcher now coordinates a complete profile checkpoint. Say
`Checkpoint Pi` to keep a rollback point, `Checkpoint status` to inspect it,
or `Rollback Pi` to restore it. Full rollback also rewinds observations,
facts, notes, learned procedures, and saved machine images to that point.
The narrower `Rollback search` command continues to retain observations.
Normal turns checkpoint automatically when no background writer is active;
closing chat waits for its learning jobs before publishing the final state.
`Sleep` retains the learning schedule across runs. In managed chat,
`run program mindsvc` keeps its Softwell image in the same profile and
checkpoint. See [coordinated recovery](../ARCHITECTURE_PROGRESS.md#coordinated-profile-checkpoints).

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

Start with the [shared prediction unit](chat.md#a-shared-recurrent-unit-for-checking-predictions). It observes surprises in both curve learning and goal planning. Can two specialists predict errors better than one shared unit? Predict before reading each outcome, compare both designs on the same stream, and keep the original unit available. Include streams with distinct behavior, identical behavior and a change halfway through. Measure prediction error, extra state, transitions and any change to chat decisions. A better error predictor alone does not establish better planning.

For every stage, run candidates in isolation with bounded resources. Keep the verifier and held-out answers outside the candidate's control. Check correctness, generalization, retained skills and cost against the prior version. Record failures, retain a rollback path and keep simulated evidence separate. Reserve fresh final tests for evaluation after selection.

The milestones are **learning knowledge**, **learning how to learn**, then **inventing and improving learning mechanisms**. Success at the first leaves the other two open.
