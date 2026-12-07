# Cold eating, round 2: three staged experiments

Standalone prototype in `~/workspace/pi-eat-weights-cold-2/`. CJ3 untouched,
no Pi life/suite/frontier run, no push/merge/deploy. All commands run with
`env -u PYTHONNOUSERSITE python3` (torch 2.15.0+cpu). Host: 1.5-CPU quota,
7.7 GiB RAM; torch threads capped at 2.

## Background

Warm eating works: a grokked mod-113 donor's *behaviour* was eaten into
`((a+b)%113)`, 5 nodes, 100% held-out
(`~/workspace/pi-eat-weights-prototype/REPORT.md`). Cold eating FAILED on the
same donor (`~/workspace/pi-eat-weights-cold/REPORT.md`): the weights give up
real structure cold (8 frequencies above the random null, in_proj top SV
13.02 vs MP edge 2.06, forward-pass reimplementation matches the donor 100%),
but three breaks stop it becoming a program: (1) the Fourier-argmax form
guarantees the answer for ANY frequency set on prime 113, so mod-113 cannot
falsify cold extraction; (2) the amplitudes are set downstream by the MLP,
not readable in the OV circuit; (3) the nonlinearity wall — attention-only
reconstruction 1.48% vs the donor, MLP key-value pairing shows no signal
(0.109 vs 0.127 shuffled, 0.143 random); the products that make `a+b` are
computed by the ReLU composition. Cold reading is real; cold eating is not.
Yet.

This prototype runs the three next steps from that report, in order. Each
step is reported before the next begins. The chain stops early only if a step
definitively solves cold eating.

Rules for all steps: extraction uses ONLY the weights — never run the donor
during extraction; the donor is run only afterwards, for verification. The
100% held-out bar is never relaxed. Every step carries its null
(shuffled/random) and the null must behave correctly or the step fails.

---

## Step 1 — Arbitrary-mapping donor (content transfer test)

### Question

Does gradient descent store an arbitrary mapping as DISCRETE key→value
pairs (each hidden unit keyed to one input, voting for one output — readable
cold), or as a distributed code (each unit firing on many inputs — not
readable as pairs)? The mapping is a fixed random permutation π over 113
tokens; the program MUST encode it, only the weights contain it, and the
form cannot supply it. The extracted program is expected to be a lookup —
this step demonstrates content transfer, not compression.

### Setup

- **Donor:** 1-hidden-layer MLP on one-hot(a), a ∈ {0..112}, output π(a).
  `Linear(113→H), ReLU, Linear(H→113)`. Trained on ALL 113 pairs (a lookup
  has no generalisation split). Full batch, AdamW lr 3e-3, early stop at
  train acc 1.0. Three variants: H=256 wd=1.0 (main), H=256 wd=0.0 (does
  weight decay drive discrete keys?), H=64 wd=1.0 (does scarcity?).
  All three memorised in **100 steps, <10 s** each.
- **Cold extraction (`s1_cold.py`):** for hidden unit h, keyset
  K_h = {a : W1[h,a] + b1[h] > 0} — a pure weight property, no input ever
  evaluated. Value v_h = column h of W2. The rule program is
  logits(a) = b2 + Σ_h v_h · relu(W1[h,a] + b1[h]). Clean units are
  |K_h| = 1 (keyed to exactly one input); the clean-only program uses
  clean units only and ABSTAINS on inputs with no clean unit.
- **Acceptance:** the clean-only program must recover the table at 100% on
  held-out probes (every probe is held-out — extraction saw no donor
  output) AND beat the shuffled null.

### Results

| variant | donor vs π | keyset median | keyset mean | frac > half | frac ≤ 3 | singletons | clean coverage | clean acc |
|---|---|---|---|---|---|---|---|---|
| H=256, wd=1.0 | 1.0000 | 95 | 94.4 | 0.996 | 0.004 | **0** | 0.000 | — (abstains) |
| H=256, wd=0.0 | 1.0000 | 95 | 93.9 | 0.996 | 0.004 | **0** | 0.000 | — (abstains) |
| H=64, wd=1.0 | 1.0000 | 102 | 97.7 | 0.969 | 0.031 | **0** | 0.000 | — (abstains) |
| random weights (null) | — | 57 | ~57 | ~0.5 | 0.000 | 0 | 0.000 | — (abstains) |

### Nulls (all correctly behaved)

- **Replication:** the full rule program reproduces the donor at **100%**
  on all 113 inputs in every variant (after the graded-activation fix
  below) — the key→value rewrite is exact, so the failure is not a bug in
  the extraction machinery.
- **Shuffle-values:** permuting W2's columns (breaking key-value pairings)
  makes the derived table match the SHUFFLED donor at 100% (extraction
  tracks the weights) and the true donor at 0.009 (specificity; the
  extracted content is specific to the weights it was read from).
  Shuffled donor vs π: 0.009.
- **Random weights:** keysets are ~Binomial random subsets (median 57),
  0 singletons — extraction abstains, as it must.

### Verdict: Step 1 FAILS — the mapping is stored as a distributed code

Gradient descent does **not** store an arbitrary mapping as discrete
key→value pairs. In every variant, **zero** hidden units are keyed to a
single input; 99.6% of units fire on more than half the inputs (median
keyset 95/113). Weight decay does not produce discrete keys (wd=0.0 is
identical), and scarcity makes it worse (H=64: median 102). The trained
donor is *more* diffuse than random weights (median 95 vs 57): its units
fire on nearly everything, and the mapping lives in the *differences*
between graded activation magnitudes and the interference of the value
vectors — not in which units fire.

The Geva key–value identity holds algebraically (the rewrite replicates
the donor exactly), but it is not a *reading*: a "key" that fires on 95 of
113 inputs is not a key. The mapping is in the weights, but not in a
readable place. The cold extraction therefore has nothing discrete to
extract, and the clean-only program abstains on every input.

**Where exactly it breaks:** at the storage level. The donor never writes
the table as pairs; it writes it as a distributed code. No amount of
cleverer key-value analysis can read pairs that were never stored. (A
donor *trained to be discrete* — e.g. the Weights-to-Code discrete
architecture in the research report — would be a different experiment; this
donor was trained the ordinary way, and ordinary training stores mappings
distributedly.)

### Process note (bug found and fixed)

The first version of `s1_cold.py` treated firing as binary — unit h
contributes v_h if it fires, 0 otherwise — dropping the ReLU magnitude.
Replication was 87.6% vs the donor, which exposed the bug: the graded
activation v_h · relu(pre) is essential. Fixed; replication is now 100%
in every variant. The keyset statistics (the actual result) were unaffected
— keysets depend only on the sign — but the bug is recorded because a
binary key→value reading does not even replicate the donor, let alone eat
it: the mapping lives in activation *magnitudes*, and any cold reader that
ignores magnitudes is wrong before it starts.

### Compute

Three donor trainings: <10 s each. Cold extraction + verification per
variant: <1 s. Step 1 total: **under 1 minute** (plus the time to write and
debug the scripts).

### Files

- `s1_train.py` — MLP permutation-donor training.
- `s1_cold.py` — cold keyset/value extraction + nulls.
- `s1_verify.py` — warm verification only.
- `donor_perm_h256_wd1.pt`, `donor_perm_h256_wd0.pt`, `donor_perm_h64_wd1.pt`
  — donor checkpoints (~0.5–2 MB).
- `s1_train_h256_wd1.log`, `s1_train_h256_wd0.log`, `s1_train_h64_wd1.log`.
- `s1_programs_h256_wd1.json`, `s1_programs_h256_wd0.json`,
  `s1_programs_h64_wd1.json` — extracted tables + keyset stats + nulls.
- `s1_verify_h256_wd1.json`, `s1_verify_h256_wd0.json`,
  `s1_verify_h64_wd1.json` — verification numbers.

---

## Step 2 — Second-order analysis of the MLP on the mod-113 donor

### Question

The OV circuit transmits frequency 7 dominantly, but the donor's TRUE logit
amplitudes are near-uniform (0.05–0.19) — the MLP equalises them — and the
logits depend on (a,b) beyond s=(a+b)%113 (within-s variance 0.22). Can
second-order analysis read, from the weights, HOW the MLP sets the
amplitudes and produces the residual? The products live in the MLP's ReLU
composition; a Jacobian (first-order) / Jacobian-variance (second-order)
analysis is the remaining cold route for this donor.

### Setup

Let x = h1 at the '=' position (the MLP's input) and
f(x) = Wout @ ln2(x + mlp(x)) + bout (final logits, weight-implied tensor
algebra). Its Jacobian at x is
J(x) = Wout @ Dln2(u) @ (I + W2 diag(mask(x)) W1), u = x + mlp(x).
Two linear models around the mean operating point xbar = mean x(a,b):
- **mean-Jacobian model** f_lin(x) = f(xbar) + Jbar (x − xbar),
  Jbar = mean over pairs of J(x). The MLP's AVERAGE linear action.
- **local-Jacobian model** f_loc(x) = f(xbar) + J(xbar) (x − xbar).
Residual decomposition R = f(x) − f_lin(x) = R_jacvar + R_local, with
R_jacvar = (J(xbar) − Jbar)(x − xbar) (the Jacobian varies across pairs)
and R_local = f(x) − f_loc(x) (what even the best single linear model
misses). Amplitudes, logit correlations, argmax matches and within-s
variances use diag.py's exact definitions from cold-1.

Cold rule (with the grey zone stated in `s2.py`): the derivation uses only
weight tensors and fixed input indices; it never uses the donor's outputs.
It DOES evaluate weight-implied intermediate quantities (attention outputs,
masks, Jacobians) at the probe inputs — the same boundary cold-1 drew in
circuit.py. Step 1's keyset analysis used no inputs at all; Step 2 needs
operating points, and that is a weaker form of "cold", recorded here
honestly. Verification (`s2_verify.py`) is the only script that runs the
donor.

### Machinery checks (these must pass before any result counts)

- **LayerNorm Jacobian** verified by finite differences: max error
  **1.28e-09**.
- **Full-map Jacobian** verified by finite differences on the donor's own
  operating points: |FD − J·v| ≤ **1.5e-05** at eps=1e-4, with |J·v| ~ 19–29.
  The Jacobian machinery is correct.
- **Replication:** the weight-implied staged pass reproduces the donor's
  argmax on **100%** of pairs, max logit diff 8.67e-06 — same as cold-1's
  circuit.py.

### Results — the linear models fail per-pair

| measure | true donor | f_lin (mean Jac) | f_loc (local Jac) |
|---|---|---|---|
| logit corr vs donor | — | **0.092** | 0.036 |
| argmax vs donor | — | **0.032** | 0.021 |
| within-s variance | 0.225 | 1.875 | 71.536 |
| amp-profile corr (all 56 freqs) | — | 0.905 | 0.903 |
| amp-profile corr (7 signal freqs) | — | 0.671 | — |

Amplitude fracs (true / f_lin): 5: 0.157/0.092, 7: 0.185/0.215,
11: 0.150/**0.296**, 21: 0.103/0.085, 37: 0.055/**0.012**,
38: 0.190/0.169, 46: 0.152/0.107. (OV-only for comparison: 7: 0.651,
5: 0.018, 11: 0.051 — profile corr 0.451 on the 7 freqs.)

Residual decomposition (within-s variance): R total **2.074**, R_jacvar
**66.528**, R_local **72.470** — against the true within-s variance 0.225.
Total variances: R 11.201, R_jacvar 66.540, R_local 81.205, logits 8.867.
The two decomposition terms are each ~6–9× the signal and nearly cancel
each other. That is the signature of expanding around a point that is not
representative: xbar has norm 0.142 while the operating points sit on a
shell at ||x|| ≈ 0.45 (mean ||x − xbar|| 0.428; the closest pair is still
0.30 away). The linearization error is already 5–8 (logit scale ~2.5) at
the closest operating point.

### Why it fails — the mask wall (diagnosed, not asserted)

- **12,606 distinct masks out of 12,769 pairs.** Essentially every input
  pair uses a different linear region of the MLP.
- Mean Hamming distance between random pairs' masks: **0.372** (37% of the
  512 units differ); within the SAME s: **0.362** — pairs with the same sum
  use different masks, which is why the within-s residual (0.22) exists.
- Mask active fraction: 0.716 on average.
- The Jacobian varies enormously across points: Jbar Fro 921 vs J(xbar)
  Fro 2420 (relative difference 0.66); directional derivatives |J·v| ~ 19–29
  per unit distance.
- The MLP contributes at full strength: ||mlp_out|| / ||x|| = **1.01** for
  the true donor.

A Taylor expansion assumes the map varies smoothly with x. Here the map is
chosen by the ReLU mask pattern — a discontinuous function of x — and the
operating points are spread across 12,606 different regions. The amplitudes
and the residual are set by *which* units fire, and which units fire is
only knowable by evaluating the network on the input. Second-order
(Jacobian-variance) analysis fails for the same reason first-order does:
the "second-order" correction is as large as the signal itself. The
nonlinearity wall is a **mask wall**, not a curvature wall.

### Nulls (all correctly behaved — and the contrast is the proof)

| null | f_lin logit corr | f_lin argmax | amp-profile corr | what it proves |
|---|---|---|---|---|
| true donor | 0.092 | 0.032 | 0.671 (7 freqs) | the failure |
| shuffle-mlp | **0.814** (vs shuffled donor) | 0.428 | 0.934 | analysis tracks weights |
| random weights | **1.000** (vs random donor) | 1.000 | 0.085 (no signal) | machinery is capable of exactness |
| specificity: shuffled f_lin vs TRUE donor | 0.041 | 0.013 | — | no leakage |
| specificity: random f_lin vs TRUE donor | −0.004 | 0.009 | — | no leakage |

The shuffled donor's MLP contributes only 0.43× ||x|| (permuted values
partially cancel) and its logits are almost all within-s variance (2.721 of
2.866 total) — it is a smoother, weaker function, so a linear model works
(0.814). The random donor's Jacobian barely varies (Jbar vs J(xbar) relative
difference 0.016) and the linearization is EXACT (1.0000). So the machinery
is proven capable of exactness where the function is linear — and the true
donor's failure (0.092) is therefore a property of the trained donor's
mask-coordinated nonlinearity, not of the analysis. The contrast
0.092 / 0.814 / 1.000 across true / shuffled / random is the experiment
working as designed.

### Verdict: Step 2 FAILS — the amplitudes and residual are not derivable by Jacobian analysis

The mean-Jacobian model improves on the OV-only amplitude story (profile
corr 0.671 vs 0.451 on the signal frequencies; it spreads the amplitudes
somewhat) but does not equalise them (11 is 2× too big, 37 is 4.6× too
small), and it fails completely per-pair (logit corr 0.092, argmax 3.2%
against T0's 0.863 / 100%). The residual cannot be decomposed into
interpretable second-order terms — the terms are larger than the signal
and cancel. The precise block: **the computation is a different linear map
for essentially every input, selected by a discontinuous mask pattern, and
no Taylor expansion in the input can capture a mask-selected map.** Reading
the amplitudes would require knowing the mask pattern per input, and the
mask pattern is only knowable by evaluating the network — which is the
forward pass, i.e. warm, not cold.

### Process notes

- Two bugs found and fixed during the build: (1) a broadcasting error in
  the LayerNorm Jacobian (`sigma.squeeze(-1)` broke the chunked case);
  (2) a wrong einsum in the MLP Jacobian (`"cj,ji->cij"` on a 3-D tensor —
  corrected to `"cih,hj->cij"`). Both were caught by the finite-difference
  unit tests before any result was computed; the FD checks (1.28e-09 and
  1.5e-05) are the evidence the final code is right.
- One ad-hoc diagnostic script OOM-killed the shell (it called the MLP
  Jacobian on all 12,769 pairs at once — a (12769,128,512) intermediate,
  ~6.7 GB). The prototype scripts themselves chunk correctly (CHUNK=256)
  and were unaffected. The diagnostic was re-run chunked.

### Compute

s2.py true donor: 30.6 s. Shuffle-mlp: 31.3 s. Random: 28.4 s.
Verification: ~6 s each. Step 2 total: **~2 minutes**.

### Files

- `s2.py` — second-order derivation (weight-only) + nulls.
- `s2_verify.py` — warm verification only.
- `s2_programs.json`, `s2_programs_shuffle.json`, `s2_programs_random.json`
  — linearised logits + Jacobians (11.5 MB each; f/f_lin/f_loc logits).
- `s2_verify.json`, `s2_verify_shuffle.json`, `s2_verify_random.json`.

---

## Step 3 — D-RASP faithful reparameterisation (research approach C)

### Question

Instead of reading pieces, compile the whole tiny donor into a symbolic
D-RASP program — faithful reparameterisation plus causal pruning. This is
the principled answer to the nonlinearity wall: if the donor can be
rewritten as select/aggregate/element_wise_op/project with the MLP
pruned to a sparse, interpretable sub-program, cold eating is solved in
full. If it cannot, report exactly what is missing and how far the method
got.

### Method (Huang et al., *Discovering Interpretable Algorithms by
Decompiling Transformers to RASP*, arXiv:2602.08857, ICML 2026)

- **Step 1 — faithful reparameterisation** into D-RASP (the paper's
  differentiable RASP: select / aggregate / element_wise_op / project)
  under the **Linear LayerNorm Assumption (LLNA)** — Theorem 3.2: LayerNorm
  is replaced by a learned scalar division, so the whole network becomes a
  composition of D-RASP primitives. The naive program is exponentially
  large in depth, so Step 1 alone is faithful but not interpretable.
- **Step 2 — causal pruning** in stages (component → path → QK product)
  with trainable gates + KL divergence + sparsity penalty (Li & Janson
  2024, optimal ablation), then primitive replacement. Match threshold
  ≥90% (Pi's bar is 100%).
- **Decisive limitation (the paper's own): models that length-generalise
  decompile; models that do not cannot** (pruning fails on the
  non-generalis­ing model).
- **Code repo:** `github.com/lacoco-lab/decompiling_transformers`. README
  read: the pipeline needs **HTCondor job queuing and adaptation**
  ("directly running it without modification or adaptation will not
  work"); scripts include model training, 3-stage pruning
  (`pruning_model.py`, `patching.py`), primitive matching, and D-RASP code
  generation (`convert_to_code.py`). The repo's code was **not run** here —
  there is no HTCondor on this host and no adapted pipeline; what follows
  is the paper's method re-implemented in miniature on the mod-113 donor
  (LLNA check + causal ablation) plus an attempt to train the paper's
  decompilable donor (unique copy).

### Step 3a — LLNA check on the mod-113 donor: HOLDS (learned scalars)

`s3_llna.py` replaces ln2's per-position sigma with (i) the mean sigma,
(ii) a per-position scalar, (iii) a scalar learned by gradient descent on
KL vs the donor (the paper's version — Appendix F: "For each receiving
vertex, a scalar constant is learned", 300 steps on a 2,000-pair subset).

| variant | argmax match (all pairs) | logit corr |
|---|---|---|
| mean-sigma | 0.0671 | 0.3653 |
| per-position scalar | **1.0000** | 0.9998 |
| learned scalar (sig1 0.0050, sig2 0.0073) | **1.0000** | 0.9967 |

The mean-sigma variant FAILS — and the reason is diagnostic: ln2's sigma
is 0.0358 on average, but per-position [0.049, 0.049, 0.009]; only
position 2 matters for the output and its sigma (0.009) is 4× smaller
than the mean. The learned scalars drove both to position 2's scale, as
predicted. **Conclusion: D-RASP Step 1 (faithful reparameterisation) is
possible for the mod-113 donor — LLNA holds with learned scalars.** But
the reparameterised program is faithful, not interpretable: the MLP stays
one element_wise_op with the full 512-unit ReLU map, and the
attention-only sub-program captures 1.48% (cold-1 T2). Step 1 rewrites the
network; it does not explain it. The interpretability has to come from
Step 2 (pruning) — which is 3b.

### Step 3b — Causal ablation on the mod-113 donor: dense graph

`s3_prune.py`, zero-ablation (the strictest test; warm — donor outputs are
the match target).

- **Heads:** ablating head 0 → 0.909, head 1 → 0.888, head 2 → 0.9998,
  head 3 → 0.981; all heads → 0.0088. No single head is essential.
- **Single units** (2,000-pair subset): mean drop 0.0002, max drop 0.0445,
  only 3/512 units drop >0.01, **502/512 units have zero individual
  effect**. The computation is massively redundant at unit level.
- **Greedy cumulative ablation** (least-important first, full set):
  10% removed → 0.9971; **25% removed → 0.6049**; 50% → 0.1605;
  90% → 0.0327. The MLP needs ~90% of its units — **no sparse sufficient
  sub-program exists at unit level**.

Caveats, recorded honestly: greedy-by-single-importance is not optimal
(the paper's gradient-based gates could do better), and zero-ablation is
stricter than the paper's optimal ablation — so these numbers are a lower
bound on prunability. But the steep collapse (0.997 → 0.605 between 10%
and 25% removed) plus the mask diversity from Step 2 (12,606 distinct
masks) make a small sufficient subset unlikely: the function is
distributed across the units in a way that no small subset carries.

### Step 3c — Unique-copy donor (the paper's setting): learns, does not generalise

Task (paper App. J.11): BOS x1..xn SEP x1..xn EOS, tokens unique from
0..149; next-token prediction; train lengths ≤50, test [51,100] and
[101,150]. Paper's model: 2 layers, 1 head, d=64, lr 1e-3, dropout 0.1 —
train 100.0 / mid 100.0 / long 99.1, length-generalised, decompiled
(6-line program). `s3_train_copy.py` reproduces that setup as closely as
the paper describes it (GPT-style, causal attention, learned absolute
positional embeddings, AdamW lr 1e-3, batch 64, loss on all positions).
Bounded attempt: wall cap 720 s, eval every 500 steps (per-token accuracy
on the copy part + exact-match sequence accuracy, three length bins).

**Run 1 (unmasked loss) — interrupted by infrastructure, not by the
experiment.** A runtime restart killed the training at step 4500
(elapsed 414 s); no checkpoint was saved, no FINAL line written
(`s3_train_copy.log` ends at step 4500). Last measured numbers: loss
4.8434, train≤50 tok 0.096 seq 0.062, mid tok 0.016, long tok 0.013.
Learning was very slow — copy had not emerged by step 4500. The loss was
stuck near 4.8 because half of it is irreducible: the first copy's tokens
are unpredictable random tokens (~ln 150 each), and their gradient is
pure noise drowning the copy signal.

**Run 2 (loss masked to the copy part only) — the one pre-committed
variant, completed.** Same everything, loss only on the predictable
positions (the copied tokens + EOS). Wall 721 s, 6950 steps, checkpoint
`donor_copy_masked.pt` saved.

| run | train≤50 tok / seq | mid 51–100 tok / seq | long 101–150 tok / seq |
|---|---|---|---|
| paper's model | 1.000 / 1.000 | 1.000 / 1.000 | 0.991 |
| run 1 (unmasked, step 4500, interrupted) | 0.096 / 0.062 | 0.016 / 0.000 | 0.013 / 0.000 |
| run 2 (loss-masked, FINAL) | **1.000 / 1.000** | 0.559 / **0.000** | 0.340 / **0.000** |

The loss masking was decisive for learning: train accuracy went from
0.096 to 1.000. But the model **does not length-generalise**: exact-match
is 0.000 at both longer bins, and per-token accuracy decays with length
(0.559 mid, 0.340 long). It learned position-specific copying at training
lengths, not the general algorithm — the classic absolute-positional-embedding
failure mode. Per the paper's own decisive limitation, a model that does
not length-generalise cannot decompile, so **D-RASP Step 1+2 on a
decompilable donor cannot be attempted here: there is no such donor in
hand.**

No further variant was run. The pre-commitment for this step was one
loss-masked variant and no iteration beyond it, and the paper's own repo
*searches hyperparameters to find* a generalising model
("may stop early once it finds a generalizing model") — obtaining one is
a search, not a single bounded run, and is beyond this prototype's budget.
What would be needed: a hyperparameter/architecture search (or a
different positional scheme — e.g. NoPE/relative positions, which are
known to generalise on copy but depart from the paper's stated setup),
plus the HTCondor pipeline adapted to this host.

### Mechanical D-RASP transcription of the mod-113 attention (sketch, not verified)

Given LLNA holds, the attention part transcribes mechanically into
D-RASP — this is what Step 1 produces, stated here so the shape of the
result is concrete rather than claimed:

```
# select: which source positions each target position attends to
# (QK scores from the weights; causal mask already in the donor)
sel = select(keys, queries, ==)          # content match on token identity
att = aggregate(sel, values)             # attention output (OV circuit)
h   = element_wise_op(mlp, att + resid)  # <- the whole 512-unit ReLU map,
                                         #    still opaque: this one line
                                         #    IS the computation
out = project(ln2_scalar(h))             # learned-scalar LayerNorm + unembed
```

The transcription is not progress by itself: it is faithful, not
interpretable, and the `element_wise_op` line carries the entire
nonlinearity that Steps 1–2 could not read. It is included only to show
exactly where the method stops: at the MLP.

### Verdict: Step 3 FAILS — no decompilable donor, and the method's prerequisites are unmet on this host

- LLNA holds (Step 1 of the method is possible on the mod-113 donor),
  but the faithful program is not interpretable, and causal ablation
  shows the MLP is dense (~90% of units needed; no sparse sufficient
  sub-program at unit level).
- The unique-copy donor learns copy perfectly at training lengths with
  loss masking (train 1.000/1.000) but does not length-generalise
  (long exact-match 0.000 vs the paper's 0.991), so by the paper's own
  rule it cannot decompile.
- The paper's pipeline itself needs HTCondor job queuing and adaptation
  plus a hyperparameter search to find a generalising model — none of
  which exists on this host in this prototype. The repo's code was read,
  not run.

**What is missing, exactly:** (1) a length-generalis­ing donor, which
requires a search the paper performs and this prototype did not; (2) an
adapted D-RASP pruning pipeline runnable on this host; (3) even with
both, no evidence that the mod-113 MLP — dense under ablation, 12,606
masks — would prune to anything interpretable. Step 3 got as far as
proving Step 1 possible and Step 2 (pruning) blocked on density; the
donor that would make the method applicable was not obtained.

### Compute

LLNA scripts (3 variants + verification): a few minutes. Ablation:
77.4 s wall. Copy training: run 1 414 s (interrupted, no checkpoint);
run 2 721 s to wall cap. Step 3 total: **~20 minutes** of compute.

### Files

- `s3_llna.py`, `s3_llna_verify.py`, `s3_llna_learned.py` — LLNA check
  (mean-sigma / per-position / learned-scalar).
- `s3_llna.json`, `s3_llna_verify.json`, `s3_llna_learned.json`.
- `s3_prune.py`, `s3_prune.json` — causal ablation (heads, units,
  greedy cumulative).
- `s3_train_copy.py` — unique-copy donor training (`--loss-mask all|copy`).
- `s3_train_copy.log` — run 1 (unmasked), ends step 4500, interrupted by
  a runtime restart; no checkpoint.
- `s3_train_copy_masked.log`, `donor_copy_masked.pt` — run 2
  (loss-masked), FINAL train 1.000/1.000, mid 0.559/0.000, long
  0.340/0.000.

---

## Overall verdict: cold eating is NOT figured out

All three steps failed, each at a different layer, and the failures
compose into one picture:

| step | question | result | where it breaks |
|---|---|---|---|
| 1 | Is an arbitrary mapping stored as discrete key→value pairs? | FAILS | **Storage.** 0 clean units in every variant; median keyset 95/113. Gradient descent stores mappings as a distributed code, not pairs. |
| 2 | Can second-order (Jacobian) analysis read the MLP's amplitudes and residual? | FAILS | **Analysis.** 12,606 distinct masks; Taylor expansion cannot capture a mask-selected map. The mask wall, not a curvature wall. |
| 3 | Does D-RASP compile the donor into a symbolic program? | FAILS | **Method prerequisites + density.** LLNA holds (faithful rewrite possible) but the MLP is dense under ablation (~90% of units needed) and the length-generalis­ing donor the method requires was not obtained (train 1.000, long exact-match 0.000). |

**The single sharpest remaining block:** gradient-trained donors do not
store their computation in any discrete, readable structure. The
computation lives in two places cold reading cannot reach: (a) the
*graded magnitudes and interference* of a distributed code (Step 1 — the
mapping is in the weights but not as pairs), and (b) the *mask pattern
selected per input* by the ReLU composition (Step 2 — the map is a
different linear function for essentially every input, and knowing which
one requires evaluating the network, i.e. warm). Every cold route either
reads structure that does not determine the answer (frequencies in the
embedding, the OV circuit — cold-1), or needs per-input information that
is only obtainable by running the donor. D-RASP (Step 3) is the principled
escape from that dilemma, but it demands a donor that generalises — which
is itself a search — and a pruning pipeline that does not run on this
host, and even on the mod-113 donor the MLP it would have to prune is
dense.

**What DID work (readings, not eatings — recorded so they are not
lost):** the Geva key→value rewrite replicates the permutation donor at
100% (the identity is exact; it is just not a reading); the forward-pass
reimplementation from weights matches the mod-113 donor at 100%
(cold-1); LLNA holds with learned scalars, so a faithful D-RASP
reparameterisation of the mod-113 donor exists; loss masking was decisive
for learning copy (train tok 0.096 → 1.000); the warm probe-to-program
route still eats behaviour at 100% held-out. None of these is cold
eating: each either reproduces the donor without explaining it, or needs
the donor's behaviour as input.

**What would change the verdict:** a donor trained to be discrete (a
Weights-to-Code-style architecture, or a sparsity/discreteness pressure
strong enough to produce clean units — Step 1 shows ordinary training
never does this); or a length-generalis­ing donor plus a working D-RASP
pruning pipeline, with a demonstration that the MLP prunes to something
interpretable rather than merely faithful; or a genuinely new cold route
that reads mask patterns from weights without evaluating the network.
Until one of those exists, cold eating remains unsolved: **cold reading
is real; cold eating is not.**

### Total compute

Step 1: under 1 minute. Step 2: ~2 minutes. Step 3: ~20 minutes
(LLNA + ablation a few minutes; copy training 414 s + 721 s). Whole
prototype: **~25 minutes** of compute, plus script-writing and debugging
time. All steps standalone; CJ3 untouched; no Pi life, suite, or frontier
run; no push, merge, deploy, or reseed.
