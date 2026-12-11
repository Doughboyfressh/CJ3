# Architecture continuation

Resumed from `d0fa584` on `pi/adaptive-prediction`. The previous chat's
unpublished continuation was unavailable; this does not recover it.

## Stage 2: first representation experiment

`src/pi/representation.pi` searches affine integer rules, optionally
conditioned on one supplied binary feature. Coefficients use training rows
only. Validation must cover both feature values. A feature-free model takes
priority when sufficient. Final evaluation answers stay outside the learner.
The JSON model can execute in a fresh process.

This establishes conditional representation selection in a toy numeric
domain. It does not generate sensors or mathematics, or demonstrate transfer
across genuinely different domains. Retirement means refitting on supplied
new observations; automatic drift detection is not implemented. Candidate
slopes range from -4 to 4, intercepts from -8 to 8, with at most 16 supplied
features. Missing or nonbinary features abstain.

```
./build.sh examples/native/representation.pi out/representation
python3 tools/test_representation.py out/representation
```

Seven external development tests passed: selection and fresh-process reuse;
feature ablation; shuffled-feature rejection; simpler replacement;
validation rejection and coverage; abstention; additional rule families.
These are not a locked benchmark. The golden is discovered by the normal
suite; Linux also runs the external evaluator. Windows remains untested.
The existing eight Phase 1 tests passed after resumption. The full
compiler/Mind suite has not been rerun for this isolated module.

## Next work, in dependency order

1. Stage 2 integration: derive feature proposals from contradictions in
   saved observations, with schemas and provenance. Evaluate a fresh
   application, retained capabilities, and drift.
2. Stage 3: admit derived operations through the existing word-library gate;
   demonstrate held-out composition under an equal search budget.
3. Stage 4: integrate disagreement-driven experiments into ordinary requests
   using existing authorized simulated instruments.
4. Stage 5: predict unseen interventions and correct wrong simulations.
5. Stage 6: generate learning/search procedures and compare against tuning
   under equal budgets, keeping the evaluator independent.
6. Stage 7: evaluate a second generation on independent tasks and rollback.
7. Stage 8: chat-to-discovery-to-reuse after restart with one evidence chain.

Do not mark these stages complete from standalone demos.
