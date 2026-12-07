# Cold-eating round 6 — causal-intervention extraction on round 5's donor

**Date:** 2026-12-07. **Directory:** `~/workspace/pi-eat-weights-novel-5/`.
**Verdict: the intervention method WORKS as a causal audit — and it does
not reach exactness, and it does not discover.**
It confirms, causally, that round 5's donor routes its computation
through the intermediate s (99.92% fidelity vs 0.88% chance, miswired
control exactly 0, nulls clean on the discriminating metrics) — evidence
the probe route cannot provide. But it stops at 99.92%, not 100%, with a
named residual; and it audits a proposed program, it does not propose
one. The probe route still does the discovering, and flat warm eating
still finds the same function on this donor.
CJ3 untouched; donor reused from round 4 (no retraining).

## Honesty note (read first)

This round is **grey-box audit, not strict cold and not discovery**. It
runs the donor's forward pass and patches internal states — like round 5,
unlike strict weights-only cold. And unlike round 5, it does not
*find* a program: the program under test (p1, p2) comes from round 5's
probe-oracle route. What this round tests is whether that program is
causally true of the donor — whether forcing the hidden state to a value
moves the donor's output the way the program predicts. All results are
on one synthetic donor; nothing here is a frontier LLM.

## 0. Frozen commitment

`frozen-round6.json`, SHA-256
`fe999f86f1186345bc19fc27b4d24e0da6d0b66142be042633c597841028945e`.

| item | value |
|---|---|
| donor | `donor_s2.pt`, SHA-256 `7b262ca3890eb299523c12b6a7845e7b390ac795bb470eb29739791f1a353e28`; TwoLayer transformer, d=128, heads=4, sequence `[a, b, c, '=']`, P=113; f(a,b,c) = ((a+b)%113 + c)%113 |
| donor accuracy | fresh-20k (seed 4242) **0.99985**, 3 errors; all 1,442,897 triples **0.999893**, 155 errors — both exactly replicate round 5 |
| recovered program | p1 = `((a + b) % 113)`, p2 = `((s + c) % 113)`, 5 nodes each, 20,763 candidates each (round 5 r5_d1.json); composed vs true function 1.0 on all triples; flat warm program `((a + (b + c)) % 113)`, 7 nodes |
| intervention site | layer-1 hidden state at the `'='` position (row 3 of 4), 128-dim; round-5 MLP probe decodes s from this row at held-out 1.0000 (a 0.5523, b 0.5505, c 0.0108 from the same row) |
| patch rule | replace the `'='` row of the target's H1 with the `'='` row from a donor run on an ordinary input whose TRUE s equals the forced value v; canonical source (a'=v, b'=0, c'=0); rows 0–2 (a, b, c positions) stay the target's own; run layer 2 on the patched H1 |
| target rule | canonical targets (a=s, b=0, c) for all (s, c) in 0..112 × 0..112 (12,769 targets); all 113 forced values v per target: 1,442,897 patches |

**Caveat (stated, as INTERVENTIONS.md does for its own donor):** every s
is reachable by some ordinary input, so a forced endpoint can also be
reached by an ordinary input — the patch tests causal routing through
the `'='` row, not an off-manifold state. Layer 2's attention reads all
four H1 rows, so the target's own a/b rows remain present under the
patch; if layer 2 read a/b directly, the patch could not move the
output. The borrowed `'='` row may also carry partial a'/b' information
(probe decodes a/b at ~0.55). Both confounds are measured by invariance
checks (§3), not assumed away.

## 1. Direction 1 — the four comparisons on the patched donor: near-exact, not exact

Grid: 12,769 canonical targets × 113 forced values = 1,442,897 patches.
Chance = 1/113 ≈ 0.0088. Wall 82.6 s.

| comparison | all patches | nonself only (v ≠ s) | starts-on-error (n=112) |
|---|---|---|---|
| (a) fidelity at destination: patched == donor's own output on an ordinary input with s=v, same c | **0.999153** (1,441,675/1,442,897) | 0.999146 | 112/112 = 1.0 |
| (b) fidelity of the change: (patched − original) % 113 == (v − s) % 113 | **0.999138** | 0.999130 | **0/112 = 0.0** |
| (c) task correctness: patched == (v + c) % 113 (true law) | **0.999215** (1,441,764/1,442,897) | 0.999208 | 112/112 = 1.0 |
| (d) miswired injection: inject (v+1)%113, count outputs equal to the prediction for v | **0.0** (0/1,442,897) | 0.0 | — |

**Endpoint view** (12,769 forced endpoints (v, c), 113 original contexts
each): 12,427/12,769 endpoints (97.32%) have all 113 contexts agreeing,
and whenever they agree the agreed value **is** p2 (agree-but-not-p2 =
0). At 12,767/12,769 endpoints the majority value across contexts is
p2. 342 endpoints (2.68%) disagree across original contexts — the
a/b-leakage effect (§3).

**The (b)-on-error pattern mirrors INTERVENTIONS.md exactly.** The doc
found "correct final answer when original context was an error 594/660;
correct modular change 22/660". Here (c) on starts-on-error is 112/112
but (b) is 0/112 — sharper, and it is arithmetic, not a new failure:
when the original donor answer is wrong, the change from a wrong
baseline cannot match the predicted change, while the patched final
answer is still correct. (b) on error contexts is *supposed* to fail.

**Verdict on direction 1: the causal audit works, at 99.92% — not
100%.** The patch moves the donor's output the way the two-step program
predicts in 99.92% of 1.44M cases, against 0.88% chance, and the
miswired control is exactly 0. That is overwhelming evidence that layer
2 reads s from the `'='` row. But per the round's bar, 99.92% is a fail
with a named residual, not a pass. The residual is diagnosed in §2.

## 2. Residual diagnosis — the named 0.08%

1,133 residual patches (0.0785%) where the patched output ≠ p2(v, c):

| residual output equals | count |
|---|---|
| the original (unpatched) output — patch ignored | 8 |
| the destination donor's output | 12 |
| **neither** | **1,114** |

The residual is **not** the patch being ignored (8/1,133) and **not**
the donor's own errors (only 12 of 113 destination errors coincide;
only 1 target error exists in the grid). In 98% of residual cases layer
2 produces a third value: the patched H1 — a borrowed `'='` row combined
with the target's own a/b/c rows — is a combination layer 2 never saw
in training, and layer 2 is ~99.92% correct on it, not 100%. The
residual concentrates by forced value: worst v=65 at **2.0%** (25× the
mean), best v=5 at 0.0%; by c worst 0.80%, by s_orig worst 0.63%.
Self-patches (v = s) have 1 residual in 12,769 (0.0078%) — even forcing
the value that is already there is not perfectly safe, because the
borrowed row differs from the target's own row in its a'/b' content.

**Named residual: layer 2's imperfection on novel patched
combinations, concentrated on certain forced values.** Patching
introduces ~7× more errors than the donor has natively (1,133 vs 155
donor errors on all triples).

## 3. Invariance checks — the two confounds, measured

Sample: 2,000 random (s, c, v) combos. Wall 14.0 s.

| check | result |
|---|---|
| target (a,b) invariance: 4 (a,b) pairs sharing s, canonical source | all 4 agree in **1991/2000 (0.9955)**; every agreeing combo equals p2; 9 combos have 2 distinct outputs |
| source invariance: 4 source inputs sharing v, canonical target | all 4 agree in **2000/2000 (1.0)**; every combo equals p2 |

The target's own a/b rows matter in ~0.45% of combos — layer 2
sometimes reads a/b directly, which is the same leakage behind the 342
disagreeing endpoints in §1. The borrowed row's source does **not**
matter at all (1.0) — the source confound is absent. This is why the
probe-guided patch variant was **not** attempted: it would address the
source row, which is already clean, and it cannot fix the actual
residual (layer 2 erring on novel combinations) or the target-side
leakage. Optimising a hidden vector to satisfy a probe while "staying
on the manifold" would introduce an off-manifold confound with no
added coverage; skipped with this reason stated, not fudged.

## 4. Nulls (mandatory) — clean on the discriminating metrics, with a methodological finding

Same grid on three null donors. Chance ≈ 0.0088. Wall 250.1 s.

| null | (a) dest. | (b) change | (c) task | (d) miswired | unpatched acc |
|---|---|---|---|---|---|
| random-weight donor | 0.469 | **0.0046** | **0.0087** | 0.0089 | 0.0086 |
| upstream shuffle (layer-1 weights shuffled, layer 2 intact) | 0.999 | **0.000003** | **0.0089** | 0.0088 | 0.0089 |
| output-row shuffle (out head rows permuted) | 0.999 | **0.0093** | **0.0089** | 0.0089 | 0.0088 |

Real donor for comparison: (a) 0.999146, (b) 0.999130, (c) 0.999208,
(d) 0.0 — vs chance ≈ 0.0088 on the nulls for (b) and (c). **All three
nulls are clean on the discriminating metrics (b) and (c). No null
succeeds; no bar fix was needed.**

**But metric (a) is non-discriminating, and the nulls prove it.**
- Random donor: patched outputs collapse to 10 distinct values (mode
  95, 56%); unpatched outputs collapse to 10 values (mode 105, 85%) —
  (a) = 0.469 is shared-collapse agreement, not causal fidelity.
- Upstream shuffle: unpatched outputs are value 10 for 12,765/12,769
  targets; patched outputs are value 10 for 99.94% of patches — (a) =
  0.999 is trivial constancy.
- Output-row shuffle: (a) = 0.99915, **bit-identical to the real
  donor's (a)** — (a) compares two outputs of the *same* (permuted)
  donor, so the permutation cancels exactly.

(a) is a same-donor consistency check, not a program test. The
intervention confirms a program only through the conjunction (a ∧ c):
on the real donor both hold; on the nulls (a) can hold artifactually
while (c) fails at chance. The verdict in this report rests on (b)
and (c), not on (a) alone. (INTERVENTIONS.md's own "exact
destinations" did not face this because its nulls tested the proposer
with exact donor comparison, not metric (a) in isolation.)

## 5. Head-to-head vs the probe-oracle route — and the collapse question

**Does intervention succeed where the probe route is bounded by oracle
fidelity? No — not as a replacement.** The probe route's bound is a
*discovery* bound: exact synthesis needs a perfect oracle, and on the
bump net the probe reads h at 0.8652, so synthesis fails. The
intervention route uses no probe and needs no oracle — but it needs a
proposed program first, and on this donor that program came from the
probe route. Interventions audit; they do not discover. The two methods
are complementary, not competing: probe-oracle discovers, intervention
audits causally. On the bump net, the program is already known from
round-4 weight-reading; an intervention audit of that program there is
a different experiment, not done in this round.

**Can the intervention test distinguish the recovered two-step program
from the collapsed flat program on THIS donor? Only as causal
structures, not as functions.** The flat program `((a+(b+c))%113)` and
the two-step program are the same function on all inputs — no
functional test can distinguish them, and the intervention does not
falsify the flat program. What it distinguishes is the routing:
- two-step routing (layer 2 reads s from the `'='` row) predicts the
  patch moves the output to (v+c)%113;
- direct routing (layer 2 reads a/b/c rows) predicts the patch changes
  nothing.
The data support two-step routing in 99.92% of cases. If layer 2 had
read a/b directly, the intervention would have failed — that would have
been evidence *against* the two-step structure. So the intervention
adds causal evidence the probe route does not provide: the donor's
mechanism is two-step, not direct. But flat warm eating still finds
the same function, so the intervention does not prove the probe route's
value over warm eating on this donor. The collapse question is still
open; the non-collapsible donor remains the named follow-up (not built
in this round, per the task).

## Overall verdict

- **The intervention method works as a causal audit** on a
  gradient-trained, non-Fourier donor: 99.92% fidelity on 1.44M
  patches vs 0.88% chance, miswired control exactly 0, source
  invariance perfect, nulls clean on the discriminating metrics. This
  is the first causal (not just correlational) confirmation that the
  donor routes through s.
- **It does not reach exactness:** 99.92%, residual named (layer 2's
  imperfection on novel patched combinations, worst forced value 2.0%).
- **It does not discover:** it needs a proposed program, which here
  came from the probe route. It does not circumvent the oracle-fidelity
  bound for discovery.
- **It does not settle the collapse question:** it proves the donor's
  routing is two-step, but the flat program remains functionally
  correct, and flat warm eating still finds it.

## Sharpest remaining block

**EXACTNESS OF THE CAUSAL AUDIT + NON-COLLAPSIBLE COMPOSITION.**
(a) The audit itself is 99.92%, not 100% — patching creates novel
input combinations for layer 2, and layer 2 errs on them. An audit
that reaches 100% would need either a donor whose layer 2 is exact on
patched inputs, or a patching method that stays on the trained
manifold. (b) The only composition donor collapses under
associativity, so no method — probe-oracle or intervention — has yet
been tested where flat warm eating fails.

## What would change the verdict

- A **non-collapsible composition donor** (e.g. y = ((s·s)%113 +
  c)%113) where flat warm eating fails at sizes ≤ 7 (or ≤ 9) but the
  probe route succeeds and the intervention audit confirms the routing.
  That is still the single experiment that would prove the route adds
  power — now with a causal audit attached.
- An intervention audit that reaches 100% on a donor, which would
  require understanding (and removing) the layer-2 patched-input
  residual, worst at forced value 65.
- A **discovery** method that does not need a perfect oracle — the
  probe route's bound and the intervention route's audit-only nature
  are two sides of the same gap: nothing yet both proposes and
  verifies a program on an imperfectly-read donor.

## Files

- `r6_common.py` — donor loading (via round 5's `r5_common`), patched
  layer-2 forward, canonical grids, source rows, programs.
- `r6_freeze.py` + `frozen-round6.json` — frozen commitment (SHA-256
  `fe999f86f1186345bc19fc27b4d24e0da6d0b66142be042633c597841028945e`).
- `r6_intervene.py` + `r6_main.json` + `r6_patched_grid.npy` +
  `r6_unpatched.npy` — the four comparisons on 1,442,897 patches.
- `r6_residual.py` + `r6_residual.json` — residual diagnosis.
- `r6_endpoints.json` — per-endpoint agreement (12,427/12,769
  all-agree, all equal p2; majority == p2 at 12,767/12,769).
- `r6_invariance.py` + `r6_invariance.json` — target (a,b) and source
  invariance.
- `r6_nulls.py` + `r6_nulls.json` — random, upstream-shuffle,
  output-row-shuffle nulls.

## Wall time

Freeze 169.6 s; main grid 82.6 s; invariance 14.0 s; residual
diagnosis ~3 s; nulls 250.1 s; endpoint analysis ~8 s. Round total ≈
9 min of compute.
