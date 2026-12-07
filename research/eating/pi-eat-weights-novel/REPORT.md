# Cold eating, round 3: four novel ideas, staged 1→4

Standalone prototype in `~/workspace/pi-eat-weights-novel/`. CJ3 untouched,
no Pi life/suite/frontier run, no push/merge/deploy/reseed. All commands run
with `env -u PYTHONNOUSERSITE python3` (torch 2.15.0+cpu). Host: 1.5-CPU
quota, 7.7 GiB RAM; torch threads capped at 2. A bridge builder owns the
CJ3 tree during this work; CJ3 was read read-only (`git show HEAD:path`)
for Idea 4 only.

## Background

Warm eating works: a grokked mod-113 donor's *behaviour* was eaten into
`((a+b)%113)`, 5 nodes, 100% held-out
(`~/workspace/pi-eat-weights-prototype/REPORT.md`). Cold eating FAILED twice
(`~/workspace/pi-eat-weights-cold/REPORT.md`,
`~/workspace/pi-eat-weights-cold-2/REPORT.md`): the weights give up real
structure (frequencies, RMT deviations, exact forward-pass reimplementation)
but no program, failing at three layers — storage (gradient descent stores
mappings as a distributed code, 0 clean units, median keyset 95/113),
analysis (the mask wall: 12,606 distinct ReLU masks out of 12,769 pairs, a
different linear map per input), and method (D-RASP needs a
length-generalis­ing donor that was not obtained; the MLP is dense, ~90% of
units needed).

All four ideas below drop the shared assumption of the failed routes — that
eating means *reading the weights as data* — and each is reported before the
next begins. The chain stops early only if an idea definitively solves cold
eating; none did.

Rules for all ideas: the 100% held-out bar is never relaxed; every idea
carries its null (random/shuffled) and the null must behave correctly or the
idea fails; derivation uses only the permitted inputs for that idea
(Ideas 1–2: weights + symbolic inputs, never concrete donor outputs during
derivation — verification afterwards only; Idea 3: the donor's weights;
Idea 4: the execution trace). The donor throughout is the grokked mod-113
1-layer transformer (`~/workspace/pi-eat-weights-prototype/donor_grok.pt`,
d=128, 4 heads, mlp 512, sequence `[a, b, '=']`, 100% test accuracy);
nulls are `donor_random.pt` and `donor_shuffled.pt` from the same directory.

---

## Idea 1 — Symbolic execution: are the mask predicates simple?

### Question

Run the donor on symbolic inputs (a, b as variables) and collect the path
conditions sign(z_h(a,b)) — the ReLU mask bit for MLP unit h — as programs.
Hypothesis: each z_h(a,b) is a low-frequency Fourier function of
s=(a+b)%113, because the weights already gave up 8 clean frequencies. If so,
the network's decision structure compresses from 12,606 regions to 512
small predicates.

### Method (`i1_sym.py`, `i1_verify.py`, `i1_control.py`)

Weight-implied staged pass (no donor model, no donor outputs): h1 at '=' via
explicit attention + LayerNorm, then z = h1 @ W1.T + b1 (N×512). Fit each
z_h by least squares against Fourier bases:
- A_s8: s-only, 8 signal freqs {5,7,11,14,21,37,38,46} (17 params)
- B_s56: s-only, all 56 freqs (113 params — the s-only upper bound)
- C_ab8: a,b-separate, 8 freqs (33 params)
- D_sab8: s + a,b-separate, 8 freqs (49 params)
The fitted program replaces exact z_h by its Fourier fit in the staged
pass. Verification (`i1_verify.py`, the only script that runs the donor
model) compares the fitted program's argmax against the donor's own
predictions on all 12,769 pairs. A constant-mask control (`i1_control.py`,
z_h replaced by its per-unit mean) measures the floor the fit must beat.

Boundary (stated honestly, same as cold-2 step 2): derivation uses only
weight tensors + input indices; it evaluates weight-implied intermediates
(h1, z_h) at the probe inputs and fits Fourier coefficients by least
squares on z_h values. It never uses the donor's outputs, so all 12,769
pairs are held out from the donor's answers.

### Results

| model | R² median | sign agreement median (baseline 0.7165) | argmax vs donor |
|---|---|---|---|
| A_s8 (s-only, 8 freqs) | **0.0001** | 0.7293 | 0.0171 |
| B_s56 (s-only, all 56) | **0.0001** | 0.7293 | 0.0171 |
| C_ab8 (a,b-separate) | **0.9696** | 0.9608 | 0.9995 |
| D_sab8 (s + a,b) | **0.9698** | 0.9610 | 0.9997 |

Staged exact-z replication vs donor: **1.0000** (max logit diff 0.0) — the
machinery is exact; the shortfall below is in the fits, not the pass.

**The hypothesis as stated is FALSE.** Even with the full 56-frequency
s-basis, z_h has R² ≈ 0.0001 against s. The MLP pre-activation is NOT a
function of s=(a+b)%113 at all. The MLP never sees the sum — it sees a and
b separately, and the "addition" emerges only through the ReLU composition
plus the output layer.

**The revised finding is real and new: the mask predicates ARE
approximately separable Fourier functions of a and b.** C_ab8 explains
96.96% of z_h variance with 33 parameters per unit; sign agreement 0.9608
against a 0.7165 majority-sign baseline; the fitted program preserves
0.9995 of the donor's argmax. D adds s-terms and gains almost nothing
(R² 0.9698, argmax 0.9997) — the s-terms are not the missing piece. The
residual ~3% is the attention-weight variation (softmax over QK scores that
are bilinear in E[a], E[b]) plus LayerNorm's 1/sigma — products and
cross-terms the separable basis cannot express. No unit reaches perfect
sign agreement (frac == 1.0 is 0.000 in every model).

### Nulls (all correctly behaved)

| donor | C_ab8 R² median | sign vs baseline | fitted argmax | constant-mask argmax |
|---|---|---|---|---|
| grok | 0.9696 | 0.9608 vs 0.7165 | 0.9995 | 0.0172 |
| random | 0.1397 | 1.0000 vs 0.9578 | 0.9336 | 0.9272 |
| shuffled | 0.1343 | 1.0000 vs 0.9850 | 0.9759 | 0.9743 |

The nulls' R² ≈ 0.14 is exactly the chance level for this basis (16 modes
per token / 113 token values ≈ 0.1416 — the design matrix's effective
sample size per token is 113, not 12,769). Their sign agreement of 1.0000
is the marginal artifact: most null units are nearly always on or off, so
a near-constant fit matches their sign. The discriminating comparison is
the fit's gain over the constant-mask baseline: grok 0.0172 → 0.9995 (the
Fourier structure does all the work); random 0.9272 → 0.9273 and shuffled
0.9743 → 0.9743 (the fit adds NOTHING). The nulls' high argmax is the
near-constant output (random donor: token 32 on 62.4% of pairs; shuffled:
token 90 on 89.5%) plus the exact h1 pathway, not Fourier structure.

### Size (both metrics reported, no hiding)

- M1 logic/decisions: C_ab8 has 512 × 33 = **16,896 coefficient-nodes**
  vs 12,606 regions. The decision structure does NOT compress below the
  region count (D_sab8: 25,088). The shared basis functions (32 cos/sin
  values, computed once) do not change this: the coefficients dominate.
- Mask data alone DOES compress: 12,769 × 512 mask bits (6.5M bits) are
  described by 16,896 coefficients — but compressing the mask data is not
  compressing the behaviour.
- M2 total constants: the donor's weights are 227,825 numbers (counted in
  Idea 4); the symbolic program's constants are weights + coefficients ≈
  **244,721 vs the 12,769-entry lookup** — ~19× bigger. A program that
  uses the weights as constants has not replaced them.

### Verdict: Idea 1 FAILS — narrowly, and informatively

The best fitted program reaches argmax 0.9997, not 1.0000; it does not
compress on either size metric. But it discovered something the earlier
rounds did not: the masks are *approximately* simple — separable Fourier
functions of a and b, not of s — and the Fourier structure carries the
computation from 0.017 (constant-mask) to 0.9995. The block is the residual
3%: attention-weight variation + LayerNorm, which are products/cross-terms
and a rational function that the separable Fourier basis cannot express
exactly. To reach 100% you need the cross-terms (512 × 256+ coefficients —
bigger than the lookup) or the exact attention/LayerNorm — i.e. the network
itself. "Approximately simple" is not "simple", and Pi's bar is exact.

### Compute

i1_sym.py ~67 s (all three donors); i1_verify.py ~68 s; i1_control.py
~27 s. Idea 1 total: **~3 minutes**.

### Files

- `i1_sym.py` — staged pass, Fourier fits, fitted logits, coefficients.
- `i1_verify.py` — donor-model verification (only script that runs donors).
- `i1_control.py` — constant-mask baseline.
- `i1_{grok,random,shuffled}.json` — fit statistics per model.
- `i1_{grok,random,shuffled}_coef.pt` — fitted coefficients.
- `i1_{grok,random,shuffled}_verify.json` — argmax vs donor per model.
- `i1_control.json` — constant-mask baselines.

---

## Idea 2 — Eat the mask partition

### Question

Idea 1 measured per-unit predicates (marginal). Idea 2 measures the
partition itself: the joint structure of the 512 mask bits across the
12,769 inputs. If the 512 predicates collapse into few distinct types, or
a few mask bits determine the output, the partition compresses — and the
two ideas cross-check: simple per-unit predicates should imply a
compressible partition, unless the bits are nearly independent.

### Method (`i2_partition.py`)

Mask matrix M (12,769 × 512 bits) from the staged pass. (a) Distinct joint
masks (region count, size distribution). (b) Greedy single-link clustering
of the 512 unit columns by Hamming fraction (thresholds 0.05, 0.10).
(c) Mutual information of each mask bit with s, then greedy forward
selection of bits whose JOINT pattern predicts s via a majority lookup;
accuracy vs k (k ≤ 12) and table size vs the 12,769-entry lookup. Mask bits
alone, no magnitudes — the magnitudes live in the linear maps/weights,
stated as a limit. (d) Cross-check: cluster membership vs Idea 1's
per-unit Fourier R².

### Results

| measure | grok | random | shuffled |
|---|---|---|---|
| distinct regions | **12,606** (max size 2; 12,443 singletons) | 12,769 (all singletons) | 6,553 (max size 8) |
| clusters @0.10 (of 512) | **497** (largest 7; 487 singletons) | 70 (largest 224) | 25 (largest 315) |
| clusters @0.05 | **512** (largest 1) | — | — |
| MI(bit; s): max / median | **0.079 / 0.018 bits** (H(s)=6.82) | 0.008 / 0.000 | 0.012 / 0.000 |
| greedy k=12 accuracy (patterns) | **0.2804** (1,410) | 0.0290 (187) | 0.1190 (639) |

The greedy curve for grok (k=8: 0.1004, k=9: 0.1369, k=10: 0.1764,
k=11: 0.2235, k=12: 0.2804) rises slowly with no knee toward 1.0. Each
mask bit carries at most 0.079 bits about the output; the output emerges
only from the graded combination of all 512 relu values through the linear
maps, not from any small subset of mask bits.

### Nulls (all correctly behaved)

The random donor's 12,769 distinct regions are the trivial consequence of
512 near-constant bits varying randomly per input; its units cluster
heavily (70 clusters, largest 224) because most units are nearly always
on. Its bits carry ~0 MI about s (max 0.008) and 12 bits predict 2.9%.
The shuffled donor is intermediate (6,553 regions, 25 clusters). The
nulls' bits are uninformative, as they must be; the grok donor's bits are
weakly informative individually (0.079 bits max) but jointly insufficient
at k ≤ 12.

### Cross-check with Idea 1 — reconciled

The two ideas agree, and the reconciliation is the finding: the predicates
are simple *as functions of (a,b)* (Idea 1: R² 0.97 per unit) but they are
*nearly independent of each other and of the output* (Idea 2: 497 distinct
predicate types, MI ≤ 0.079 bits, 12 bits → 28%). The decision structure
is simple locally (per unit) and incompressible globally (jointly). The
per-region linear maps would dominate any partition program in any case:
12,606 regions × a linear map each is astronomically larger than the
lookup, even if the partition program itself were free.

### Verdict: Idea 2 FAILS — decisively

The partition does not compress. 12,606 regions, 497 distinct predicate
types, 12 mask bits predict 28% of the output. The mask bits are not the
right object to compress: the output is determined by the graded magnitudes
through the linear maps, and the magnitudes are the weights.

### Compute

~66 s total (all three donors). Idea 2 total: **~1 minute**.

### Files

- `i2_partition.py` — mask matrix, regions, clustering, MI, greedy lookup.
- `i2_{grok,random,shuffled}.json` — region/cluster/MI/greedy numbers.
- `i2_{grok,random,shuffled}_mask.npy` — mask matrices (bool).

---

## Idea 3 — Train donors to be eaten (edible architectures)

### Question

Co-design the donor: train a tiny donor on mod-113 using an architecture
discrete by construction, so its weights ARE programs. Then cold-extract
from it. Two numbers, reported separately: (a) is it eatable (extraction
verifies at 100% held-out, shorter than lookup)? (b) does it still hold
real knowledge (accuracy vs an ordinary donor of the same size, 100% test)?

### Method (`i3_edible.py`)

Architecture: 1-hidden-layer network on one-hot(a) ⊕ one-hot(b) with SIGN
activations trained by straight-through estimator (STE):
h = sign(W1 x + b1) ∈ {+1,−1}^H, logits = W2 h + b2. By construction the
computation IS a program: each unit is a binary threshold predicate, and
because x is one-hot, W1[h]·x = u_h[a] + v_h[b] — a separable threshold.
Cold extraction reads W1, b1, W2, b2 from the checkpoint; the program is
exact by construction (the replication check must pass or it is a bug).
The eating question is whether the per-token tables u_h, v_h and the
output columns W2[:,h] are THEMSELVES simple — Fourier in token index —
measured by least-squares R² against the 8 signal frequencies (and all 56,
where a full basis is vacuous: 113 coefficients span any 113-value table).
The Fourier-compressed program replaces the tables by their fits and is
verified against the donor.

Pre-commitment: sign-STE, H=64, lr 1e-3, up to 20k steps, early stop at
test ≥ 0.999; one retry at H=128 / lr 3e-3 if the first run fails to reach
train 0.99. No further variants. Same 30% train split as the grok donor.

### Results

| run | train | test | best test | steps |
|---|---|---|---|---|
| bin64 (H=64, lr 1e-3) | 0.28 | 0.0001 | — | 20,000 |
| bin128 (H=128, lr 3e-3) | 0.5326 | **0.0000** | 0.0086 | 20,000 |
| ordinary grok donor (reference) | 1.0000 | 1.0000 | — | 5,500 |

Loss plateaued (bin64 ~2.6, bin128 ~1.6). The binary donor memorises
partially (train 0.53) and generalises NOT AT ALL (test 0.0000, best
0.0086 ≈ chance 0.0088).

Extraction (both runs; replication 1.0000 — exact by construction):

| run | R² U/V/W2 median (sig8) | compressed argmax (sig8) | compressed constants | full constants |
|---|---|---|---|---|
| bin64 | 0.147 / 0.138 / 0.144 | 0.0108 | 3,441 | 21,873 |
| bin128 | 0.140 / 0.141 / 0.141 | 0.0137 | 6,769 | 43,633 |
| random null (H=64) | 0.124 / 0.142 / 0.134 | 0.0406 | 3,441 | 21,873 |

The sig8 R² ≈ 0.14 is exactly the chance level for 8 frequencies on 113
values (16/113 ≈ 0.1416) — the trained donors' tables are Fourier-random,
indistinguishable from the random null. The all56 fits are R² 1.0000 and
compressed argmax 1.0000 in every run including the null — vacuous, because
a 113-parameter basis spans any 113-value table; its constants (21,873 /
43,633) exceed the lookup anyway. The compressed sig8 programs are smaller
than the lookup (3,441 / 6,769 < 12,769) but do not verify (argmax ≈
chance). The full programs (21,873 / 43,633 constants) exceed the lookup.

### Nulls (correctly behaved)

The random binary donor's tables are Fourier-random at the same chance
level (R² 0.12–0.14), and its compressed program does not verify (0.0406).
The trained donors are indistinguishable from the null on every table
statistic — the training put no Fourier structure into the tables at all.

### Verdict: Idea 3 FAILS — on both numbers

(a) Not eatable in the compressed sense: the program is exact by
construction, but its tables are Fourier-random; the compressed program
does not verify, and the exact program's constants exceed the lookup.
(b) Not knowledgeable: test 0.0000. The discrete architecture holds no
generalisable knowledge and only partial memorised knowledge. **It solves
the wrong problem**: the form is discrete, but the training cannot put
knowledge into that form. Caveat, stated plainly: this could be an
optimisation failure (STE is notoriously hard to train) rather than a
capacity failure — the experiment as pre-committed (two configs, 20k steps
each) gives a clear negative, and the burden is on the discrete
architecture to be trainable, not only discrete. A better training recipe
(annealing, no weight decay, different optimiser) is an open question, not
an attempted variant.

### Process note (bug found and fixed)

The first extraction crashed with a shape error (`W2f` was transposed:
(128,113) instead of (113,128)). The checkpoints were saved before the
crash, so the bug was fixed (`W2f = X @ solW`, no transpose) and only the
extraction re-run — no retraining. The training numbers above are from the
original runs and were unaffected.

### Compute

bin64: ~120 s; bin128: ~175 s; extraction + null: ~18 s. Idea 3 total:
**~5 minutes**.

### Files

- `i3_edible.py` — sign-STE donor, training, cold extraction, null.
- `donor_bin64.pt`, `donor_bin128.pt`, `donor_random_bin.pt`.
- `i3_train_bin64.log`, `i3_train_bin128.log`.
- `i3_bin64.json`, `i3_bin128.json`, `i3_random_bin.json`.

---

## Idea 4 — Softwell as the instrument

### Question

Pi's machine already loads model files and runs kernels (the modeled chip
in `examples/native/rt.pi`: `rt_gpu_launch`, `rt_sw_gpu`, `rt_sw_mvf32`,
`rt_sw_mvq8`, `rt_gpu_get`; `chipworld.pi` enumerates kernel variants,
launches each, reads the bus clock, keeps only exactly-correct variants).
Let Pi watch the machine EXECUTE a donor and learn the program from the
execution trace (kernel launches, order, data flow, bus traffic) instead of
from the weights or from probing. Does the trace reveal the program in a
way the weights do not?

### Method (`i4_trace.py`, read-only)

1. The donor's forward pass written as a KERNEL PROGRAM: a sequence of
   chip kernel calls (mvf32 matmuls + elementwise ops) with shapes —
   QKV projection, 4 heads × (QK scores, softmax, AV), out projection,
   LayerNorm, MLP up, ReLU, MLP down, LayerNorm, unembedding: **21 calls**.
2. Trace simulation in Python (donor weights, chunked): run the kernel
   program on all 12,769 inputs, recording per call the op, shapes, and
   output checksums/stats. Verify the trace's outputs match the donor at
   100% (faithful execution). Assert the kernel sequence is identical
   across chunks (input-independence check).
3. Analyse: (a) is the sequence input-dependent? (b) do the trace's
   measurements (per-call activation stats — max/mean abs, active fraction
   — which on the real chip drive mvq8 scales and cycle counts) predict s
   or the output? Fourier R² of each stat vs s and vs a,b separately.
   (c) Reconstruct the program from the trace (kernel sequence + shapes)
   and report its size vs the lookup.
4. Nulls: random / shuffled donors — same kernel program; the trace must
   not distinguish them except through the weights.
5. Bridge gap: what full Pi-driven tracing needs and what it would add.

The chip source was read via `git show HEAD:examples/native/rt.pi` and
`HEAD:examples/native/chipworld.pi` (read-only; the bridge builder owns the
working tree). CJ3 was not edited and its suite was never run.

### Results

| measure | grok | random | shuffled |
|---|---|---|---|
| trace faithful (argmax vs donor) | **1.0000** | 1.0000 | 1.0000 |
| kernel calls per forward pass | **21** | 21 | 21 |
| program constants (weights) | **227,825** vs lookup 12,769 | 227,825 | 227,825 |
| kernel sequence input-dependent? | **no** (identical across all chunks) | no | no |
| stat R² vs s (best of 5 stats) | 0.0433 (z_maxabs) | 0.0009 | 0.0016 |
| stat R² vs a,b (best) | 0.1194 (z_active_frac) | 0.1951 (h1_maxabs) | 0.1666 (z_maxabs) |

The kernel sequence is identical for every input (the assertion across
chunks holds) — a transformer forward pass is straight-line: no
data-dependent control flow. The reconstructed program is the 21-call
kernel sequence plus 227,825 weight constants — ~18× the lookup. The
trace's measurements predict s at R² ≤ 0.04 (grok) and ~0.00 (nulls); they
predict a,b separately only weakly (≤ 0.12 grok, ≤ 0.20 nulls — the nulls'
higher values are per-token magnitude effects of their random embeddings,
not algorithm). The trace reveals the IMPLEMENTATION (operation order,
shapes, dataflow) and the chip's cost accounting; it does not reveal the
ALGORITHM (the Fourier structure, the addition).

### Nulls (correctly behaved)

All three donors have byte-identical trace structure: 21 calls, same
shapes, same constant count. The trace cannot distinguish the grok donor
from a random one except through the weights it carries — which is the
point: the trace is the architecture restated, and the architecture is
already known from the donor's definition. The nulls' traces are faithful
(1.0000) because the kernel program is the donor's forward pass by
construction, not because the trace ate anything.

### What the bridge adds — and does not add

Full Pi-driven tracing needs the bridge (in progress): dedicated chip
phrases (`check the chip`, `run chipworld`, `run the chip search`),
background jobs, and recording traces into `.pi-profile/`. That enables
the WORKFLOW — Pi driving the machine, running programs, reading results
from chat — and it is the missing piece for Pi's agency over its machine.
It does NOT by itself make traces eatable: the trace's content is the
architecture skeleton, available from the source already. The trace would
be informative for a donor with data-dependent control flow (dynamic
routing, early exit, conditional compute), where the sequence varies per
input and reveals decisions. Transformers and MLPs have none — their
traces are input-independent by construction. That scope condition is the
precise limit of this idea.

### Verdict: Idea 4 FAILS — as an eating route for this donor

The trace is faithful (1.0000) and the kernel program is short (21 calls),
but it is the architecture, not the algorithm, and its constants (227,825)
dwarf the lookup. It succeeds as a workflow demonstration — Pi can watch
the machine execute and read the trace — and it fails as an eating route,
because for straight-line donors there is nothing in the trace that the
weights and the source do not already say.

### Compute

~58 s total (all three donors). Idea 4 total: **~1 minute**.

### Files

- `i4_trace.py` — kernel program, trace simulation, analysis, nulls.
- `i4_{grok,random,shuffled}.json` — faithfulness, calls, constants,
  stat R² values.

---

## Overall verdict: cold eating is NOT figured out

All four ideas failed, each at a different layer, and the failures compose
into one picture:

| idea | question | result | where it breaks |
|---|---|---|---|
| 1 Symbolic execution | Are mask predicates simple Fourier functions? | FAILS (0.9997, not 1.0) | **Exactness.** Predicates are *approximately* separable-Fourier (R² 0.97) but the residual 3% (attention-weight variation + LayerNorm) breaks exactness, and the program's constants exceed the lookup. |
| 2 Mask partition | Does the partition compress? | FAILS | **Joint structure.** 12,606 regions, 497 distinct predicate types, 12 bits → 28%. Simple per-bit, incompressible jointly. |
| 3 Edible architectures | Can a discrete-by-construction donor be eaten AND knowledgeable? | FAILS (both numbers) | **Trainability.** Test 0.0000; tables Fourier-random (R² = chance). The form is discrete; the training cannot put knowledge into it. |
| 4 Softwell trace | Does the execution trace reveal the program? | FAILS (as eating) | **Scope.** The trace is input-independent for straight-line donors — the architecture restated, not the algorithm. |

**The single sharpest remaining block:** the computation's content lives
in the *interaction* — between units (graded magnitudes), between a and b
(products/cross-terms), between the mask and the values. Every cold route
that isolates one side of an interaction (weights alone, masks alone,
traces alone, a discrete form alone) reads structure that does not
determine the answer. The only operation that combines the sides is the
forward pass itself — i.e. warm. There is no known static representation
of a gradient-trained network's computation that is both *exact* and
*shorter than its behaviour table*: the exact programs are the network
itself (faithful rewrites: Ideas 1, 4) or its behaviour table (lookup), and
every compressed representation is approximate (99.95%, not 100%).

**What DID work (readings and partials, recorded so they are not lost):**
- The mask predicates are approximately separable Fourier functions of a
  and b (R² 0.97, sign 0.96, carrying the computation from 0.017 to
  0.9995) — but NOT functions of s (R² 0.0001 even with the full basis).
  The MLP never sees the sum.
- The mask data compresses (16,896 coefficients vs 6.5M mask bits) even
  though the program does not.
- The kernel program is faithful (1.0000) and short (21 calls) — the trace
  is a program-shaped view of the computation, and for data-dependent
  donors it could reveal decisions.
- The binary donor's program is exact by construction (replication 1.0) —
  the discrete form works as a representation; what fails is training
  knowledge into it.

**What would change the verdict:**
- A donor trained to be discrete AND trainable — a training method that
  puts generalisable knowledge into a discrete form (Idea 3's open
  problem), not only a discrete form.
- A symbolic form that captures the attention-weight variation +
  LayerNorm exactly with few terms (Idea 1's residual 3%) — the cross-terms
  and the rational function, without exploding the coefficient count.
- A donor with data-dependent control flow, where traces vary per input
  (Idea 4's scope condition) — the trace could then reveal decisions the
  weights do not state.
- Or accepting approximate eating: 99.95% is not 100%, and Pi's bar is
  exact verification. Relaxing the bar would be a different project with
  different guarantees, not a fix to this one.

Warm eating still works; cold eating is not figured out — now with four
more precisely diagnosed failures and one genuinely new positive (the
approximately-simple separable Fourier masks).

### Total compute

Idea 1: ~3 min. Idea 2: ~1 min. Idea 3: ~5 min. Idea 4: ~1 min. Whole
prototype: **~11 minutes** of compute, plus script-writing and debugging
time. All steps standalone; CJ3 untouched (read-only `git show` for Idea 4
only); no Pi life, suite, or frontier run; no push, merge, deploy, or
reseed.
