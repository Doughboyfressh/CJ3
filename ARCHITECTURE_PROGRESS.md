# Integrated architecture continuation

Resumed from `d0fa584` on `pi/adaptive-prediction`. The previous chat's
unpublished continuation was unavailable. The standalone representation
experiment in `c945253` remains an initial research fixture.

`src/pi/cognition.pi` now participates in ordinary native chat through
`demonstrations.pi` and `chatlessons.pi`. It uses the existing demonstration
journal, profile, Mind evaluator, independent Pi-in-Pi verifier, shared
Softwell prediction feedback, and `what did you learn?` report. There is no
Python learner or separate model service in the runtime.

## Eight-stage goal and current evidence

| Stage | Integrated mechanism | Remaining requirement |
| --- | --- | --- |
| 1. Evolving neurons | Existing shared/specialized Softwell predictor receives actual discovered-program prediction feedback. | General neuron function/rule/connection invention is unproven. Adaptive routing retains its session trial. |
| 2. Expandable mathematics | Pi generates comparison predicates and conditional specialist bodies when flat/composed rules fail. | Finite predicate search is not arbitrary concept or mathematics invention. |
| 3. Executable knowledge | Discoveries compile to Mind trees, pass its verifier, persist, and become compositional building blocks. | Admission to the nightly wordlib registry requires its separate effort gate. |
| 4. Autonomous curiosity | Ordinary unresolved questions trigger disagreement simulation and a distinguishing question; answers resume the original request after restart. | This path asks the user; existing instrument autonomy is not extended to these programs yet. |
| 5. Internal universe | Competing programs simulate outputs to select observations; Imagine executes a verified program without creating evidence. | This is a bounded numeric world, not general causal simulation. |
| 6. Algorithm invention | Verified discoveries generate executable replay decision lists with an enumeration fallback and measured retained-task candidate checks. | This is search-result reuse, not a newly invented learning algorithm or fresh-family learning improvement. |
| 7. Recursive self-improvement | Successive replay generations inherit prior procedures, require lower aggregate candidate checks with exact retained answers, and support rollback. | The two-generation test establishes replay improvement, not general recursive architectural improvement. |
| 8. Unified cognition | Discovery, clarification, Mind verification, prediction, feedback, explanation, reporting, simulation and restart reuse share chat/profile. | Full integration with the nightly word library and all domains remains unfinished. |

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

## Evidence and bounds

The learner accepts two nonnegative integer inputs through existing example
phrasing. It searches addition, subtraction, multiplication, small constants,
composition with retained bodies, and generated comparison/conditional trees.
Limits: 128 distinct examples per task, 32 retained programs, eight replay
guards, and 16 candidate explanations. Failed search abstains.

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

```
./build.sh examples/native/chat.pi out/chat
python3 tools/test_cognition.py out/chat
python3 tools/test_neuron_evolution.py out/chat
```

The cognition integration tests cover compound discovery and reuse;
generated context and invalidation; retained-program composition; saved
questions; real-answer resumption; two replay generations, retention and
rollback; truncated checkpoints; contradictory observations; and routing
answers to the correct pending lesson. They also check
explanations, simulation separation, shared feedback and reporting.
The Linux full suite includes them. Windows runtime is not locally verified.

Local validation on this continuation: `./test.sh` completed successfully:
compiler fixpoint, 64 golden programs, existing dialogue integration, nine
cognition tests, eight neuron tests, and seven representation tests. The
compiler seeds were reported stale by the existing suite and were not reseeded.

## Next research gates

1. Admit discoveries through the actual nightly word-library effort gate,
   preserving evidence and dependencies; never fabricate a certificate.
2. Connect generated questions to compatible authorized instrument schemas.
3. Expand beyond reuse to genuinely generated learning procedures, evaluated
   on fresh families under equal budgets.
4. Evaluate a second learning-procedure generation on independent tasks,
   retained capabilities, and rollback of all affected state.
5. Demonstrate cross-domain conversation using those same discoveries.
