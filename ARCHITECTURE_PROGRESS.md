# Integrated architecture continuation

Resumed from `d0fa584` on `pi/adaptive-prediction`. The previous chat's
unpublished continuation was unavailable. The standalone representation
experiment in `c945253` remains an initial research fixture.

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
| 1. Evolving neurons | Existing shared/specialized Softwell predictor receives actual discovered-program prediction feedback. | General neuron function/rule/connection invention is unproven. Adaptive routing retains its session trial. |
| 2. Expandable mathematics | Pi generates comparison predicates and conditional specialist bodies when flat/composed rules fail. | Finite predicate search is not arbitrary concept or mathematics invention. |
| 3. Executable knowledge | Discoveries compile to Mind trees, pass verification, persist, and enter nightly word learning through its actual effort gate. Supported nightly words return to chat as compositional candidates. | Transfer is restricted to the supported two-input integer grammar; broad skill composition remains open. |
| 4. Autonomous curiosity | Ordinary unresolved questions select and read compatible local simulated instruments, journal observations, and resume the request automatically. Without a unique tool, Pi can ask for a distinguishing observation. | Instrument schemas are exact, local, and bounded; open-ended experiment design remains open. |
| 5. Internal universe | Competing programs simulate outputs to select observations; Imagine executes a verified program without creating evidence. | This is a bounded numeric world, not general causal simulation. |
| 6. Algorithm invention | Verified discoveries generate executable replay decision lists with an enumeration fallback and measured retained-task candidate checks. | This is search-result reuse, not a newly invented learning algorithm or fresh-family learning improvement. |
| 7. Recursive self-improvement | Successive replay generations inherit prior procedures, require lower aggregate candidate checks with exact retained answers, and support rollback. | The two-generation test establishes replay improvement, not general recursive architectural improvement. |
| 8. Unified cognition | Discovery, instruments, clarification, Mind verification, nightly word learning, prediction feedback, explanation, simulation and restart reuse share the existing runtime and profile. | Cross-domain transfer and complete unification of the host and Softwell persistence paths remain unfinished. |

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
digits, or hyphens for the basename. The autonomous selector sees available
settings and candidate predictions, not their answers. Each request permits
at most eight readings. Multiple instruments claiming the same wording do
not trigger an arbitrary automatic choice.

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

## Evidence and bounds

The learner accepts two nonnegative integer inputs through existing example
phrasing. It searches addition, subtraction, multiplication, small constants,
composition with retained bodies, and generated comparison/conditional trees.
Limits: 128 distinct examples per task, 32 retained programs, eight replay
guards, and 16 candidate explanations. Failed search abstains.
Nightly reuse admits at most 32 supported bodies to the candidate pool, with
bounded depth and size; cyclic and unsupported words are ignored.

At least five examples are required. Selection reserves the last two;
conditional branches each require two training cases and a validation case.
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

The current focused run passes 15 cognition and five nightly integration
tests. The normal practice curriculum admitted one word from three distinct
chat-discovered programs, with three probe records. The controlled gate test
admitted a reusable `(head + last) * last` operation. A fresh task requiring
`(a+b)*b+a` fails with that vocabulary removed and succeeds with it restored,
including a new input after restart. A separate run of the native `mind`
entry point used by `Sleep`, with an active profile and a one-night genome,
also admitted that operation and saved all three chat episodes.

Local validation on December 11, 2026: `./test.sh` passed the compiler
fixpoint, all 64 golden programs, the existing native dialogue integration,
15 cognition tests, five nightly integration tests, eight neuron tests, and
seven representation tests. The suite reported the pre-existing compiler
seeds as stale; they were not reseeded. Windows execution was not verified.

## Next research gates

1. Expand beyond reuse to genuinely generated learning procedures, evaluated
   on fresh families under equal budgets.
2. Evaluate a second learning-procedure generation on independent tasks,
   retained capabilities, and rollback of all affected state.
3. Demonstrate cross-domain conversation using those same discoveries.
4. Extend neuron function and connection evolution beyond the existing
   specialization/merge mechanism, with held-out retention checks.
5. Unify host-profile and Softwell storage while preserving their evidence,
   dependency, and rollback guarantees.
