# Cold eating, round 4: attack construction, and eat what matters

Standalone prototype in `~/workspace/pi-eat-weights-novel-3/`. CJ3 untouched,
no Pi life/suite/frontier run, no push/merge/deploy/reseed. All commands run
with `env -u PYTHONNOUSERSITE python3` (torch 2.15.0+cpu). Host: 1.5-CPU
quota, 7.7 GiB RAM; torch threads capped at 2. A replay-dreaming builder owns
the CJ3 tree during this work; CJ3 was never touched.

## Background

Warm eating works: a grokked mod-113 donor's *behaviour* was eaten into
`((a+b)%113)`, 5 nodes, 100% held-out
(`~/workspace/pi-eat-weights-prototype/REPORT.md`). Cold eating has failed
15 ways (cold-1, cold-2, novel Ideas 1–4, round 3 Ideas 1–4 — read
`~/workspace/pi-eat-weights-novel-2/REPORT.md` for the full record). The
sharpest block has MOVED: it is now also a DONOR-CONSTRUCTION block —
gradient descent builds computation either distributed and incompressible
(when it groks) or unlearnable in the discrete/compositional form cold
eating needs (MoE routing: no donor learned in 5 attempts; two-step
composition: no donor grokked in 3 attempts). Round 4 attacks construction,
not extraction — no more variations on reading a grokked dense donor.

Round 4 also starts eating what matters, per the user's scaling answer:
Pi will not eat a trillion-parameter model whole — it eats it piece by
piece, one circuit/skill/fact family at a time, and the library compounds.
What matters, ranked: reasoning circuits first, skills second, knowledge
as retrievable DATA third; most weights (noise/redundancy), fluency, style,
and the model's mistakes do not matter.

Each direction below is reported before the next begins. Rules: the 100%
held-out bar is never relaxed where exactness is claimed; every direction
carries its null (random/shuffled) and the null must behave correctly or
the direction fails.

---
## Direction 1 — Teach the donor step by step (curriculum)

### Question

Round 3 Idea 4 failed because no 2-layer composition donor grokked from
scratch (design A: test 0.0150 after 20,000 steps; design B: loss stuck
at chance). Train the composition donor with a curriculum: grok step 1
first, freeze it, then train step 2 on top. Target: f(a,b,c) =
((a+b)%113 + c)%113. If the curriculum donor groks, it has a grokked
multi-step intermediate — exactly the structure cold eating needs. Then
cold-extract from it with the symbolic/Fourier methods from the earlier
rounds and report whether the intermediate makes extraction work where
the dense donor failed.

### Method (`d1_curriculum.py`, `d1_extract.py`, `d1_mech.py`, `d1_probe.py`)

Stage 1: 1-layer transformer, sequence `[a, b, c, '=']`, target
(a+b)%113; c is a uniform-random DISTRACTOR (target does not depend on
it), so the input distribution and the 4-row positional embedding already
match stage 2 exactly. Stage 2: 2-layer transformer; layer 1 copied from
the stage-1 donor and FROZEN (tok, pos, attn1, ln1, mlp1, ln2); only
layer 2 (attn2, ln3, mlp2, ln4) and a fresh out head are trained, on the
full composition, 30,000 train triples. Control: identical 2-layer model
with a RANDOMLY initialised, frozen layer 1. Extraction: forward decode
of Fourier(s) from the frozen layer-1 hidden state at '='; separable-
and tensor-product Fourier fits of layer 2's MLP pre-activations in
(s, c) and (a, b, c); staged replacement argmax vs the donor; full size
accounting. Mechanism check vs the warm donor (same decode, same
Fourier analysis of embeddings/out head). MLP probe to distinguish
"s absent" from "s present but nonlinear".

### Results

**Stage 1, first attempt (d=64): never grokked.** 15,000 steps, test
0.0145, loss 0.38 — memorised, never generalised. The run was stopped
there (stage 2 on a memorised layer 1 cannot test the curriculum) and
re-run at d=128.

**Stage 1, d=128: grokked at step 5,500, test 1.0000** (wall 545 s).
Trajectory mirrors the warm donor exactly (same grok step): test climbs
0.018 → 0.030 → 0.072 → 0.114 → 0.530, with a transient instability at
step 4,500 (loss 4.55, test 0.021) that recovers by step 5,500. Width was
the issue, not the distractor: d=64 never groks, d=128 groks at the same
step as the no-distractor warm donor.

**Stage 2: grokked at step 1,000, test 0.9999** (wall 143 s). Test
0.734 at step 500, 0.9999 at step 1,000. Against round 3's from-scratch
2-layer donor (test 0.0150 after 20,000 steps), the curriculum is a
qualitative difference, not a speedup: grok vs never.

**Control (random frozen layer 1): test 0.0137 after 5,000 steps.**
Loss falls slowly (4.87 → 3.04) but test never leaves chance. The
grokked intermediate is what makes stage 2 learnable — not the frozen
architecture, not the extra layer.

**The intermediate is really there — nonlinearly.** MLP probe (2-layer,
hidden 128, 3,000 steps, 20k samples): s from H1 **1.0000**; a from H1
0.552; b from H1 0.551; c from H1 0.011 (chance — layer 1 genuinely
ignores the distractor); y from H2 1.0000; y from H1 0.010 (chance).
Layer 2 combines s (from H1) with c to get y. The curriculum built a
genuine two-step computation with a grokked intermediate — the first
composition donor ever built in this programme (round 3 failed three
times to build one).

**But the extraction fails — because the mechanism is non-Fourier.**
Linear/Fourier decode of s from H1: R² 0.155 (8 freqs), 0.184 (56
freqs). The warm donor's baseline on the same test is 0.313 / 0.164 —
the decode test itself is weak (LayerNorm + distributed representation),
so the curriculum donor is about half as linearly decodable, not zero.
The decisive difference is the embeddings: stage-1 tok Fourier R²
**0.052** (warm donor: 0.213), out-head Fourier R² **0.033** (warm:
0.258). The stage-1 donor's embeddings and out head are essentially
NOT Fourier (at/below the random null, ~0.14 in cold-1). The distractor
is the only difference in the recipe — it pushed gradient descent to a
different, non-Fourier mechanism for the same task.

Layer-2 z fits: separable (s, c) R² median **0.0022**; tensor-product
R² 0.0143; separable (a, b, c) R² 0.0034. Staged replacement argmax vs
the donor: separable **0.0151**, tensor **0.0156** (chance ≈ 0.0088).
The Fourier-based cold extraction finds nothing in this donor — not
because the intermediate is absent (the MLP probe proves it is there
and used), but because the donor does not speak Fourier.

Size, for the record: total separable program 97,777 constants vs the
1,442,897-entry behaviour table — the size bar PASSES, but the
exactness bar fails catastrophically (0.015 argmax), so the direction
fails overall. A small wrong program is not an eating.

### Verdict: Direction 1 is MIXED — construction SOLVED, extraction STILL FAILS

The curriculum builds the grokked intermediate: stage 2 groks in 1,000
steps where from-scratch never groks in 20,000, the control fails, and
the MLP probe proves s is in H1 and used. That closes the
donor-construction block for this task — the first composition donor
exists. But cold extraction still fails, and it fails for a new reason:
the mechanism. Gradient descent's choice of mechanism is not under our
control, and the extractor only works when it matches the donor's
mechanism. The Fourier methods from the earlier rounds were built on
the warm donor's Fourier structure; this donor is non-Fourier, so they
find nothing. The block has moved again: from extraction, to
construction, to MECHANISM — even when you build the right structure,
gradient descent may implement it in a form your extractor cannot read.

### Compute

Stage 1 d=64: 507 s (15,000 steps, no grok). Stage 1 d=128: 545 s
(grokked at 5,500). Stage 2: 143 s (grokked at 1,000). Control: 637 s
(5,000 steps). Extraction + mechanism + probe: ~60 s. Direction 1
total: **~32 minutes** wall.

### Files

- `d1_curriculum.py` — stage 1 / stage 2 / control.
- `d1_extract.py` — forward decode, layer-2 z fits, staged argmax, size.
- `d1_mech.py` — warm-donor baseline decode + embedding Fourier.
- `d1_probe.py` — MLP probe of s/a/b/c from H1, y from H2/H1.
- `d1.json` (d=64 attempt), `d1_d128.json`, `d1_extract.json`,
  `d1_mech.json`, `d1_probe.json` — all numbers above.
- `donor_s1.pt` (d=64, memorised), `donor_s1_d128.pt` (grokked),
  `donor_s2.pt` (curriculum composition donor, test 0.9999).

---
## Direction 2 — Pi as the trainer (program-generated weights)

### Question

Stop eating gradient-trained donors. Search for a PROGRAM that generates
the weights of a network that computes a small task: the program outputs
the weight matrices, the network runs, and the network must match the
task at 100% on held-out inputs. Then show the eating: recover the
generating program from the weights alone — the weights are a compiled
form of the program, and the program is the eating. A donor born edible.

### Method (`d2_program_weights.py`)

Construction (template, hand-designed from the task structure — same
honesty standard as the warm prototype, whose DSL contained the answer's
ingredients). Task: (a+b)%m on one-hot(a) ⊕ one-hot(b). Layer 1: h =
a+b, a single linear unit with W_a = [0..m-1, 0..m-1]. Hidden: ReLU(h-t)
for thresholds t in {-1, ..., 2m-1}. Output: logit_c = Σ over v with
v % m == c of bump_v(h), where bump_v(h) = ReLU(h-(v-1)) − 2·ReLU(h-v) +
ReLU(h-(v+1)) is the exact indicator 1[h == v]. So logit_c = 1 iff
h % m == c, and argmax is (a+b)%m. Exact by construction.

(A) Search: enumerate the construction's discrete parameters (modulus m
in {5, 7, 11, 13, 17, 113}, bump shape in {triangular, step}) — generate
weights, evaluate on a 2,000-pair probe set, verify survivors on ALL
pairs. The template is hand-designed; the search fills in the discrete
parameters. (B) Eating — recover the program from the weights COLD
(weights only, no donor outputs): W_a is a ramp; thresholds read off the
hidden biases; each W_b row is a sum of (+1,−2,+1) triples centred at
v ≡ c (mod m) — recover m from the spacing between consecutive triple
centres and c from the offset. Rebuild the network from the recovered
program and verify 100% on all pairs. (C) Nulls: shuffled weights,
random weights, a modulus control (m=7 network — recovery must return
7, not 113), and a gradient-trained MLP control on the same task (the
same recovery applied to its weights must find nothing).

### Results

**Search: the triangular construction is exact at every modulus.**
12 candidates tried; triangular verifies at 1.0000 on probes and 1.0
on ALL pairs for m = 5, 7, 11, 13, 17, 113. The step shape fails
everywhere (probe 0.0045–0.195) — it is a step function, not an
indicator, as predicted. The search genuinely discriminates: one shape
works, one does not.

**Eating — the program is recovered from the weights cold, exactly.**
For m=113: W_a is exactly the ramp [0..112, 0..112] (corr 1.0);
thresholds consecutive (−1..225); ALL rows are (+1,−2,+1) triples;
recovered modulus **113.0**; all centre diffs equal; phases match rows;
the network rebuilt from the recovered program verifies at **1.0 on all
12,769 pairs**. The modulus control returns **7.0** for the m=7 network
— the recovery READS the modulus from the weights, it does not assume
it.

**Nulls all correctly rejected.** Shuffled weights: W_a ramp corr
−0.062, triples fail, thresholds not consecutive. Random weights: ramp
corr 0.001, triples fail. Neither yields a program.

**Contrast — the gradient-trained MLP is not program-generated.** Plain
MLP (hidden 256), 8,000 steps: test **0.0027** (memorised, never
grokked). Same recovery applied to its first-layer weights: max |ramp
corr| over 256 rows **0.353**, mean 0.052 — no row is a ramp. Gradient
descent does not produce weights with this structure; the program
does.

**Size:** the generating program is the template + one constant (the
modulus) — a few dozen nodes. The generated network has 26,445 weights;
the behaviour table has 12,769 entries. The program is far smaller than
both. The weights are a compiled form of a small program, and the
program is recoverable from the weights alone.

One bug found and fixed during the run: the first version's triple
range included v = 2m−1 = 225, whose third threshold (226) lies outside
the threshold set, so row 112's second triple was truncated and the
recovery reported `all_rows_triples_ok: false` even though the network
verified at 1.0 (the truncated bump is dead — h never reaches 225).
Fixed by restricting v to {0..2m−2}; the recovery then passes fully.
The fix is recorded here, not hidden: the first run's numbers are in
`d2.log` history, the fixed run's in `d2.json`.

### Verdict: Direction 2 PASSES — a donor born edible IS eatable

A network whose weights are generated by a small program can be eaten
cold: the program is recovered exactly from the weights alone, verified
at 100%, with all nulls correctly rejected. This is the first cold
eating result in the programme — but it is eating a donor that was
DESIGNED to be edible, not a gradient-trained donor. The contrast with
the MLP control is the point: gradient descent does not produce
program-generated weights, so this does not solve cold eating of
gradient-trained models. It proves the edible-by-construction thesis
and gives Pi a concrete target: if Pi ever trains (or grows) a network
whose weights come from a program, eating it is solved. The open
question it leaves is how Pi gets from gradient training to
program-generated weights — which is Direction 1's mechanism problem
from the other side.

### Compute

Wall 120 s total (search + recovery + nulls + the 8,000-step MLP
control). Direction 2 total: **~2 minutes**.

### Files

- `d2_program_weights.py` — construction, search, cold recovery, nulls,
  MLP control.
- `d2.json` — all numbers above. `d2.log` — run log.

---
## Direction 3 — Scale warm eating to a real small model: eat what matters

### Question

One tiny transformer (2 layers, d=64, 4 heads, 115,121 params) trained
on FOUR behaviours at once — the first step from one donor per behaviour
toward a real model with many behaviours. Eat it piece by piece, warm:
(a) skills/reasoning (S0/S1/S2), one behaviour at a time, each program
verified exactly at 100% held-out; (b) factual knowledge (S3) as
RETRIEVABLE DATA — a lookup table the program queries — not as logic.

  S0 copy-first: [SK0, a, b, '='] -> a
  S1 copy-last:  [SK1, a, b, '='] -> b
  S2 add-mod:    [SK2, a, b, '='] -> (a+b)%113
  S3 facts:      [SK3, k, 0, '='] -> v[k], a fixed table of 20 facts

Training: mixed batches, skill weights S2 0.5 / S0 0.2 / S1 0.2 / S3 0.1
(S2 is the grokking long pole; the others learn fast). S0/S1/S2 train on
30% of their 12,769 pairs; S3 trains on all 20 keys.

### Method (`d3_multiskill.py`, `d3_continue.py`)

Warm induction per skill: exhaustive probing of the skill's full input
space, then the enumerator (same design as the warm prototype: AST sizes
1/3/5/7, leaves {a, b, 0..5, 113}, ops {+, −, *, %}, signature dedup on
200 probes, survivors must match 100% on the induction split, verified
100% on held-out). Facts: probe all 20 keys, record the table, verify it
reproduces the model's outputs at 100%. Nulls: shuffled model — all four
inductions must fail.

### Results

**Training: all four skills learned; S2 groks in the multi-task mix.**
First run, 6,000 steps (early stop at ≥0.999): S0 1.0, S1 1.0, S2
0.99966, S3 1.0 (wall 430 s). S2 trajectory: 0.018 → 0.032 → 0.185 →
0.952 → 0.998 → 0.9997 — grokking, slightly slower in wall steps than
the single-task warm donor (5,500) but S2 only gets half the batches,
so it reached 0.99966 on ~3,000 of its own steps. S1 dipped transiently
to 0.9993 at step 3,000 (multi-task interference) and recovered to 1.0.

**The first run's S2 eating exposed a stopping-threshold artifact.**
The eaten S2 program was ((a+b)%113), but held-out match was 0.99963,
not 1.0 — because the DONOR was 0.99966: the program is the true
function, the donor is wrong on ~4 pairs. Rather than report a blemish
caused by the stopping rule, training was continued from the checkpoint
(`d3_continue.py`): +1,000 steps → **all four skills at 1.0** (wall
287 s). The first run's numbers are kept in `d3.json` for the record;
the numbers below are the continued donor's.

**Eating on the improved donor — all four exact:**

| skill | program / artefact | nodes | candidates tried | held-out match |
|---|---|---|---|---|
| S0 copy-first | `a` | 1 | 1 | **1.0 (10,769/10,769)** |
| S1 copy-last | `b` | 1 | 2 | **1.0 (10,769/10,769)** |
| S2 add-mod | `((a + b) % 113)` | 5 | 20,763 | **1.0 (10,769/10,769)** |
| S3 facts | table, 20 entries | — | — | **exact (matches true facts)** |

**Nulls all correctly rejected.** Shuffled model: S0/S1/S2 no program
found after **2,123,181 candidates each** (full scan to size 7); S3
table near-constant (only tokens 108/53) and does not match the true
facts.

**The library:** 115,121 parameters → 3 programs (7 nodes total) + a
20-entry fact table, reproducing 38,327 behaviour-table entries
(3 × 12,769 pairs + 20 keys). Skills as programs, facts as data — the
split the user asked for, demonstrated in one model.

**What scales and what does not.** Scales: per-behaviour warm eating —
the same method, the same 100% bar, works unchanged on a multi-skill
model, and multi-task training did not hurt S2 grokking (it reached 1.0
on ~3,500 of its own steps vs 5,500 single-task; the shared
representation may have helped — one run, not proven). Does not scale
yet: this is still a tiny synthetic model (4 behaviours, 115k params),
not a real LLM; the skills do not compose (no two-step skill was eaten
— that is Direction 1's territory); and the eating is warm (behaviour),
not cold. The GPT-2/SmolLM route was not attempted: no `transformers`
or `safetensors` library is installed, and a pretrained model is not
guaranteed 100% correct on a closed task, which would break the
verification bar exactly as the 0.99966 donor did here. That route
needs a donor-correctness step first.

Two process notes: a runtime restart killed the first continuation
attempt (shell-`&` backgrounding, no checkpoint — the run was
relaunched via the runtime-tracked background mechanism with `-u` and
direct redirect, and completed); and the `tee | tail` pipeline buffers
output, which hid progress for several minutes — later runs used direct
redirect.

### Verdict: Direction 3 PASSES — warm eating scales to a multi-skill model

All four behaviours in one model were eaten exactly — three skills as
programs, one fact table as retrievable data — with all nulls correctly
rejected. This is eating what matters, piece by piece, in the form the
user specified. It does not touch cold eating: the weights were never
read. But it is the first demonstration that the warm route works on a
model with more than one behaviour, which is the precondition for
eating anything real.

### Compute

First run: 430 s training + ~4 min eating/nulls. Continuation: 287 s
training + ~1 min re-eating. Direction 3 total: **~17 minutes** wall
(including the restart-killed attempt).

### Files

- `d3_multiskill.py` — multi-skill training + warm eating + nulls.
- `d3_continue.py` — continue training to S2 == 1.0, re-eat.
- `d3.json` (first run), `d3_continue.json` (continued donor) — all
  numbers above. `d3.log`, `d3_continue.log` — run logs.
- `donor_multi.pt` (S2 0.99966), `donor_multi2.pt` (all skills 1.0).

---
## Overall verdict: cold eating is NOT figured out — but round 4 moved two blocks

| direction | target | outcome |
|---|---|---|
| 1 — curriculum | build a grokked composition donor, then extract | **MIXED.** Construction SOLVED (first composition donor: stage 2 groks in 1,000 steps vs never in 20,000 from scratch; control fails; MLP probe proves s is in H1 and used). Extraction FAILS (layer-2 z R² ~0.003; staged argmax 0.015) — the donor's mechanism is non-Fourier, so the Fourier methods find nothing. |
| 2 — program-generated weights | a donor born edible | **PASSES.** The generating program is recovered exactly from the weights cold (modulus 113.0 read off the weights; rebuilt network 1.0 on all pairs; nulls rejected). First cold eating result in the programme — on a donor DESIGNED to be edible, not a gradient-trained one. |
| 3 — eat what matters | warm eating on a multi-skill model | **PASSES.** All four behaviours eaten exactly (3 programs + 20-entry fact table); nulls rejected. Warm, not cold. |

**Cold eating of gradient-trained models is still not figured out.**
But round 4 changed the picture in two places where the earlier rounds
only failed:

1. **The construction block is closed for the composition task.**
   A curriculum builds a donor with a grokked multi-step intermediate.
   Round 3 failed three times to build one; round 4 built one on the
   first serious attempt. The remaining question is no longer "can the
   structure be built" but "can it be read".

2. **Cold eating is PROVEN possible — in the edible-by-construction
   case.** A network whose weights come from a program can be eaten
   cold, exactly, with nulls. The gap is now precise: gradient descent
   does not produce program-generated weights (Direction 2's MLP
   control: max ramp corr 0.353, never grokked), and when it does build
   the right structure it may implement it in a mechanism the extractor
   does not speak (Direction 1's non-Fourier donor).

**The single sharpest remaining block is now MECHANISM.** Gradient
descent chooses the mechanism, and the extractor only works when it
matches. Two routes would change the verdict: (a) a training method
that produces a discrete / program-generated representation BY
CONSTRUCTION rather than by extraction — Direction 2 shows what that
buys, Direction 1 shows gradient descent will not do it on its own;
(b) a mechanism-agnostic extractor — the MLP probe proves s IS in H1
at 1.0000 even though no linear/Fourier method can see it, so a
synthesiser that can use a nonlinear probe as an oracle (rather than
assuming a basis) might extract what the Fourier methods cannot. That
is the genuinely new direction for round 5. Warm eating still works —
it eats behaviour, not weights — and now scales to multi-skill models.

### Total compute, round 4

Direction 1: ~32 min. Direction 2: ~2 min. Direction 3: ~17 min.
**Round 4 total: ~51 minutes** wall (plus one killed d=64 stage-1
attempt and one restart-killed continuation attempt, both recorded
above, not hidden).
