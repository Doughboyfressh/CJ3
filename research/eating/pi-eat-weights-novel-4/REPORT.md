# Cold-eating round 5 — the mechanism-agnostic extractor (probe-oracle)

**Date:** 2026-12-07. **Directory:** `~/workspace/pi-eat-weights-novel-4/`.
**Verdict: the probe-oracle pipeline WORKS — and its value is UNPROVEN.**
It extracts the composition donor's full program exactly (first extraction
of any kind on `donor_s2.pt`, where Fourier methods scored 0.015), but on
that donor it adds nothing over flat warm eating, because the composition
collapses by associativity. And the route is only as good as the probe:
it fails on the bump net, where the probe is imperfect, and exact-match
synthesis amplifies probe errors — a 0.9998-accurate oracle still fails.
CJ3 untouched; all donors reused from round 4 (no retraining from scratch
except the bounded layer-2 continuation in §1b).

## Honesty note (read first)

The probe route is **grey-box, not strict cold**. It reads the donor's
internal hidden states via forward passes — it is not weights-only, and
it is not pure warm (behaviour-only) either: the intermediate supervision
comes from *inside* the donor (hidden states), never from donor input–
output pairs. The final verification is against the donor on all inputs.
Nothing in this round claims strict-cold extraction. All results are on
synthetic donors (one composition donor, one warm donor, one
program-generated donor); nothing here is a frontier LLM.

## 0. The finding that defined the round (round 4)

`donor_s2.pt` (2-layer transformer, f(a,b,c) = ((a+b)%113 + c)%113,
layer 1 frozen from a grokked stage-1 donor, test 0.9999) has its
intermediate s = (a+b)%113 decodable from layer-1 hidden state H1 at
1.0000 by an MLP probe, while no linear/Fourier method can see it
(embeddings R² 0.052, staged argmax 0.015 = chance). The probe proves
the answer IS in the hidden state; this round tests whether a synthesiser
can use the probe as an oracle.

## 1. Direction 1 — probe-oracle extraction on the curriculum donor: PASS (with a caveat)

Donor: fresh-20k test acc **0.99985** (3 errors); on all 1,442,897 triples
the donor is **0.999893** vs truth (155 errors). The 100% bar is therefore
on the TRUE function (D3 precedent), with program-vs-donor reported
separately.

| step | result |
|---|---|
| s from H1 (MLP, hidden 128, 3000 steps) | held-out **1.0000** (n_test 4000) |
| a from H1 / b from H1 / c from H1 | 0.5523 / 0.5505 / 0.0108 (round-4 replication) |
| y from H2 | 1.0000 |
| capacity sweep, s from H1 | hidden 4 → 0.6702, **8 → 0.9985, 16 → 1.0000**, 32/64/128 → 1.0000 |
| oracle, fresh 20k triples | **1.0000** |
| oracle, induction set (2000) | agreement vs true s **1.0000** (2000/2000) |
| p1: (a,b) → oracle s | **`((a + b) % 113)`**, 5 nodes, 20,763 candidates, 1 s |
| p2: (oracle s,c) → donor y | **`((s + c) % 113)`**, 5 nodes, 20,763 candidates, 1 s |
| p1 vs true s, all 12,769 pairs | **1.0000** |
| composed vs TRUE function, all 1,442,897 triples | **1.000000, 0 wrong** |
| composed vs donor, all triples | 0.999893 (= donor's own accuracy) |
| disagreement == donor-error set | **True** (program agrees with truth exactly where the donor is wrong) |

**The caveat — flat warm eating also succeeds.** The flat-warm control
(same enumerator, no probe, (a,b,c) → donor y, sizes ≤ 7) FOUND
**`((a + (b + c)) % 113)`**, 7 nodes, 2,912,540 candidates, 190 s.
Verified: flat program vs truth on all triples **1.0**; vs donor
**0.999893** (identical to the composed program's numbers). The reason
is arithmetic, not luck: ((a+b)%113 + c)%113 = (a+b+c)%113 by
associativity and mod-distribution, so the two-step composition collapses
into a single size-7 program that never needs the intermediate. **The
probe route works, but on this donor it does not demonstrate added power
over flat warm eating.** Any composition of the form (g(a,b) % m ⊕ c) % m
with ⊕ ∈ {+, ×} collapses the same way — the intermediate is not
load-bearing for the final function.

Wall: 653 s (direction 1 script) + 397 s (flat-program all-triples
verification).

### 1b. Donor continuation (bounded attempt to reach test 1.0): did not reach 1.0

Continued layer-2 training (layer 1 frozen, same fixed sets as
`train_stage2`, lr 1e-3, up to 1500 steps, stopped by operator at 250):

| step | test acc | errors |
|---|---|---|
| 0 | 0.99995 | 1 |
| 1 | **0.39755** | 12,049 |
| 250 | 0.99995 | 1 |

A single AdamW step at lr 1e-3 catastrophically perturbs the grokked
donor (0.99995 → 0.39755); the model re-groks within 250 steps. The
grokked solution is a sharp, fragile minimum. Stopped at 250 steps:
the truth-based verification in §1 already gives a complete account, so
the continuation's marginal value did not justify ~25 more minutes. A
lower-lr continuation (e.g. 1e-4) might nudge to 1.0 without the
transient; not attempted. No checkpoint saved (1.0 not reached).

## 2. Direction 2 — controls

### (a) Warm mod-113 donor (Fourier donor): PASS

Probe s-from-H held-out **1.0000**; oracle fresh-20k **1.0000**;
induction agreement 1.0000; program **`((a + b) % 113)`** (20,763
candidates); verify vs donor on all pairs **1.0000**, vs truth **1.0000**.
The machinery works on the Fourier donor. Wall: part of 190 s.

### (b) Round-4 direction-2 program-generated donor (bump net): FAIL

Donor acc on 20k pairs 1.0000. Hidden activations are a thermometer code
for h = a+b, so the intermediate is *exactly* present.

| step | result |
|---|---|
| probe h from hidden (hidden 128, 3000 steps) | held-out **0.8652** |
| probe s from hidden | held-out 0.9645 |
| oracle induction agreement | 0.867 |
| p1 synthesis | **None** (2,123,181 candidates, full scan) |
| p2 synthesis | **None** (1,327,368 candidates, full scan) |

**Diagnosis: the probe is the bottleneck, not the information.**
Direct count-decode of h from the hidden activations is **1.0**
(h = #active units − 1), so the information is exactly present — the
MLP probe just cannot read it perfectly at the standard recipe. Probe
diagnostics: hidden-128/8000-steps → **0.9998**; hidden-256/3000-steps →
0.9638; s-probe hidden-128/8000-steps → 0.9967. The probe needs more
optimisation to read a thermometer code, even though the code is trivial.

**Retry with the 8000-step probe: still FAILS.** Oracle induction
agreement 0.9990 (**2 errors / 2000**); p1 **None** (2,123,181);
p2 **None** (1,327,368). This is the sharpest diagnostic of the round:
**exact-match synthesis amplifies probe errors.** The oracle must be
PERFECT on the induction set; 0.9998 is not enough, because 2 wrong
labels in 2000 block any exact program. (P(all 2000 correct) at 0.9998
per-point accuracy is ≈ 0.67 — a coin flip even for a near-perfect probe.)

Complementarity worth stating plainly: the oracle route FAILS on the
bump net, the one donor where direct weight-reading already solves
extraction cold (round 4 D2); it PASSES on `donor_s2`, where direct
reading fails. Neither method is universal.

## 3. Direction 3 — nulls (mandatory)

Chance = 1/113 ≈ 0.0088. Probe = MLP hidden 128, 3000 steps, n_test 4000.

| null | probe held-out | oracle | synthesis (2.1M candidates) | verdict |
|---|---|---|---|---|
| random-weight donor | 0.0117 | 110 distinct values, agreement vs true s 0.013 | **None** | clean fail ✓ |
| shuffled-weight donor (original bar) | 0.0065 | **1 distinct value: 88 × 2000**, agreement 0.011 | found `(113 - (5 * 5))` = 88 (8,990 tried) | **DEGENERATE — bar was wrong** |
| shuffled-weight donor (fixed bar) | 0.0065 | same collapsed oracle | **None** (1,343,682 tried) | clean fail ✓ |
| shuffled probe targets | 0.0115 | agreement 0.0095 | **None** | clean fail ✓ |
| flat warm on random donor outputs | — | — | **None** (3,232,410 tried) | clean fail ✓ |

**The shuffled null "succeeded" and the bar was wrong — as the task
anticipated.** The probe collapsed to a constant predictor (88 for every
induction point), and the constant program 88 matched it trivially. A
constant program is not an extraction; it is the probe's abstention in
program form. The fix: `search()` now excludes constant programs by
default (`require_vars=True` — a program must mention a variable), and
the oracle's output distribution is recorded (distinct values, mode).
Re-run with the fixed bar finds nothing. The random donor's oracle, by
contrast, is varied (110 distinct values, mode only 75/2000), so its
null was clean from the start. **No pass is claimed for any null.**

## 4. Direction 4 — distill the probe itself (second angle): FAIL

No sklearn on this host, so CART is implemented in `r5_d4_distill.py`
(greedy Gini splits, best-first growth, cached best splits). Decision
tree on (H1 → s), train 10k / test 10k:

| max leaves | depth | held-out acc | features used |
|---|---|---|---|
| 7 | 4 | 0.0630 | 6 |
| 15 | 9 | 0.1244 | 11 |
| 31 | 11 | 0.2196 | 22 |
| 63 | 13 | 0.4187 | 29 |
| 127 | 17 | **0.8218** | 40 |

127-leaf tree on fresh 20k triples: **0.8243** (generalises — it learns
real structure, just slowly). The probe's function is not readable as a
small tree: accuracy grows roughly log-linearly with leaves, projecting
~1000+ leaves for ~1.0, which is not an interpretable program. The
representation is smooth/rotational, not axis-aligned — trees are the
wrong basis for it. (The small-MLP distillation is the capacity sweep in
§1: a hidden-16 probe already decodes s at 1.0000, so the representation
is low-dimensional and simple — just not tree-shaped.)

## Overall verdict

**The probe-oracle pipeline works, and it does not yet prove its value.**

- It extracts a gradient-trained, non-Fourier composition donor exactly
  (composed program = true function on all 1,442,897 triples, 0 wrong) —
  the first extraction of any kind on `donor_s2`, where every
  linear/Fourier method failed. That is a real result: the probe is a
  mechanism-agnostic way to *see* an intermediate that no analytic
  method can see.
- But the extraction is not *needed* on this donor: flat warm eating
  finds the same function at size 7 by associativity. The probe route's
  marginal value over warm eating is **unproven**, not disproven.
- The route's reliability is bounded by probe fidelity, and probe
  fidelity is not guaranteed by information content: on the bump net the
  intermediate is exactly present (count-decode 1.0) yet the standard
  probe reads it at 0.8652, and even a 0.9998 probe fails exact synthesis
  because 2 oracle errors in 2000 block it.
- Tree distillation fails: the probe's function is not small-tree-readable.

What this round proves: a nonlinear probe can serve as a synthesis
oracle for a gradient-trained donor, end to end, at 100% held-out. What
it does not prove: that the oracle route eats anything warm eating
cannot, or that it works on any donor whose probe is imperfect.

## Sharpest remaining block

**ORACLE FIDELITY + NON-COLLAPSIBLE COMPOSITION — two facets of one block.**
(a) Exact synthesis needs a *perfect* oracle on the induction set, and
probe perfection is an optimisation property, not an information
property: the probe can be 0.9998 while the information is exactly
present. (b) The only composition donor available collapses under
associativity, so the probe route has never been tested on a composition
where flat warm eating fails. Until both are addressed, the route is a
working pipeline with no demonstrated advantage.

## What would change the verdict

- A **non-collapsible composition donor** where flat warm eating fails
  at sizes ≤ 7 (or ≤ 9) but the probe route succeeds. That is the single
  experiment that would prove the route adds power.
- **Error-tolerant synthesis**: search for a program matching the oracle
  on all but *k* induction points, then verify the candidate against the
  donor/truth on all inputs. This directly attacks the probe-fidelity
  amplification (§2b) — a program that matches 1998/2000 oracle labels
  and verifies at 100% against the donor is a real extraction, and the
  current exact-match bar throws it away.
- A probe with a perfection guarantee (or a probe whose errors are
  detectable — e.g. decode-confidence gating, so synthesis only trusts
  high-confidence oracle labels).

## Next genuinely new direction (round 6)

Build a **non-collapsible composition donor** and run probe-oracle vs
flat warm on it, with error-tolerant synthesis. Concrete donor: stage 1
grok s = (a+b)%113 (reuse `donor_s1_d128.pt`'s layer 1), freeze, stage 2
learn y = ((s·s)%113 + c)%113 — the intermediate is squared, so it
appears twice and the outer % cannot be distributed through the square;
the flat form is large while the decomposed form is two size-5 programs.
If stage 2 will not grok that, use a 3-step donor
(((a+b)%113 + c)%113 + d)%113 with a fourth input, or an intermediate
used in two places (y = (s + (s·c))%113). Pair it with error-tolerant
synthesis (allow ≤ k oracle disagreements, verify on all inputs). If the
probe route wins there and flat warm fails, the route's value is proven;
if flat warm wins there too, the composition-collapse hypothesis is wrong
in an interesting way and the block moves again.

## Files

- `r5_common.py` — donor loading, hidden-state extraction, MLP probe,
  memoised enumerator (sizes ≤ 5, streamed size 7), verification helpers,
  `require_vars` guard (added after the null incident).
- `r5_d1_oracle.py` + `r5_d1.json` + `r5_d1.log` — direction 1.
- `r5_d1_continue.py` + `r5_d1_cont.json` — donor continuation (§1b).
- `r5_d1_flat_verify.json` — flat program vs truth/donor on all triples.
- `r5_d2_controls.py` + `r5_d2.json` — warm + bump controls.
- `r5_d2_bump_retry.py` + `r5_d2_bump_retry.json` — bump retry, 8000-step probe.
- `r5_d3_nulls.py` + `r5_d3.json` — nulls (incl. the degenerate hit).
- `r5_d3_shuffled_fix.py` + `r5_d3_shuffled_fix.json` — shuffled null, fixed bar.
- `r5_d4_distill.py` + `r5_d4.json` — tree distillation (own CART, no sklearn).

## Wall time

Direction 1: 653 s + 397 s (flat verification). Continuation: 299 s
(stopped at step 250). Direction 2: 190 s + 636 s (bump probe diagnostics)
+ 171 s (retry). Direction 3: 235 s + 60 s (fix-up). Direction 4: 14 s.
Round total ≈ 44 min of compute, plus one crashed first run of
direction 1 (~360 s, enumerator bug: even-sized child splits — fixed in
`r5_common.py`, verified by re-finding `((a+b)%113)` in exactly 20,763
candidates, matching round 4 D3's count).
