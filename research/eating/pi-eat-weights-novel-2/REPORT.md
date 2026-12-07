# Cold eating, round 3: four NEW novel algorithms, staged 1→4

Standalone prototype in `~/workspace/pi-eat-weights-novel-2/`. CJ3 untouched,
no Pi life/suite/frontier run, no push/merge/deploy/reseed. All commands run
with `env -u PYTHONNOUSERSITE python3` (torch 2.15.0+cpu). Host: 1.5-CPU
quota, 7.7 GiB RAM; torch threads capped at 2. A replay-dreaming builder owns
the CJ3 tree during this work; CJ3 was never touched.

## Background

Warm eating works: a grokked mod-113 donor's *behaviour* was eaten into
`((a+b)%113)`, 5 nodes, 100% held-out
(`~/workspace/pi-eat-weights-prototype/REPORT.md`). Cold eating has failed
seven ways (cold-1, cold-2, novel/ Ideas 1–4 — read
`~/workspace/pi-eat-weights-novel/REPORT.md` for the full record). The
sharpest block: the computation's content lives in the INTERACTION —
between units (graded magnitudes), between a and b (products/cross-terms),
between mask and values; every cold route isolating one side reads
structure that does not determine the answer; the only operation combining
the sides is the forward pass itself (warm). The one near-miss: symbolic
execution got a separable-Fourier mask model to 0.9997 argmax vs the donor,
missing the last 3% to attention-weight variation + LayerNorm. The open
doors named in the last report: (a) a donor trained to be discrete AND
trainable, (b) a symbolic form closing the residual 3%, (c) a donor with
data-dependent control flow.

Each idea below targets one named gap, is reported before the next begins,
and carries the same rules: the 100% held-out bar is never relaxed; every
idea carries its null (random/shuffled) and the null must behave correctly
or the idea fails; derivation uses only the permitted inputs per idea. The
donor throughout is the grokked mod-113 1-layer transformer
(`~/workspace/pi-eat-weights-prototype/donor_grok.pt`, d=128, 4 heads,
mlp 512, sequence `[a, b, '=']`, 100% test accuracy); nulls are
`donor_random.pt` and `donor_shuffled.pt` from the same directory.

---

## Idea 1 — Close the residual 3% (second-order symbolic)

### Question

Round 3 Idea 1 found the MLP mask predicates are approximately separable
Fourier functions of a and b (C_ab8: R² 0.9696, argmax 0.9995) but NOT
functions of s (R² 0.0001). The residual ~3% is attention-weight variation
+ LayerNorm. Is the residual itself simple? A two-stage program
(separable-Fourier masks + a small correction program for the residual)
must reach 1.0000 argmax vs the donor on all 12,769 pairs AND be shorter
than a 12,769-entry lookup, or the exact size of the failure is the answer.

### Method (`j1_residual.py`)

Exact structure (from the weights, staged pass — no donor outputs):
`x = c + Σ_h [α_{h,0} u_h(a) + α_{h,1} v_h(b)]` (pre-LN1 at '='),
`z_h = (P_h + Σ_{h'} [α_{h',0} Q_{h,h'}(a) + α_{h',1} R_{h,h'}(b)]) / σ(a,b) + S_h`.
So the residual is, to first order, a sum of (shared scalar of (a,b)) ×
(per-unit separable Fourier function). Shared scalars: δα (8: per head,
pos 0/1, minus mean), δ(1/σ) (1). The experiment: (A) rank analysis of
the per-side coefficient matrices (512×16 each); (B) SVD of the residual
matrix R (12769×512) and fits of its top left-singular factors against a
330-term shared dictionary [1, Fourier_a/b, δα, δ(1/σ), δα×Fourier,
δ(1/σ)×Fourier], full and sparse-8; (C) compressibility of the downstream
pieces (out.weight / tok.weight columns as Fourier functions of token,
SVD rank of mlp.2.weight and attn.out_proj.weight, QK logits and V tables
as Fourier functions of a/b, σ² and μ against a 289-term tensor-product
Fourier basis); (D) assemble the best two-stage program (rank-r factored
base + rank-k shared-factor correction, exact downstream) and verify
argmax vs the donor; count total constants vs the lookup. Follow-ups:
SVD rank of the exact-z matrix, of relu(z), of h1, and the energy of
relu(z) inside the 33-dim separable-Fourier column space.

### Results (grok)

| measure | grok | random | shuffled |
|---|---|---|---|
| C_ab8 R² median | **0.9696** | 0.1397 | 0.1343 |
| coef-a rank @99.9% / @99.99% | **8 / 8** | 16 / 16 | 8 / 8 |
| coef-b rank @99.9% / @99.99% | **8 / 8** | 16 / 16 | 8 / 8 |
| factored rank-8 base: argmax / consts | **0.99945 / 8,960** | 0.9308 / 8,960 | 0.9760 / 8,960 |
| factored rank-12 base: argmax / consts | 0.99953 / 13,184 | 0.9327 | 0.9760 |
| residual SVD rank @99% / @99.9% | **34 / 43** | 70 / 95 | 59 / 78 |
| residual Frobenius norm | 12.52 | — | — |
| top-8 residual-factor dict R² (full 330 terms) | 0.66–0.85 | 0.75–0.94 | 0.68–0.83 |
| top-8 residual-factor dict R² (sparse, top 8 terms) | **0.04–0.16** | 0.04–0.54 | 0.05–0.16 |
| corrected r8 k4 / k8: argmax | **0.99930 / 0.99930** | 0.9346 | 0.9759 |
| corrected r12 k8 / r16 k8: argmax | 0.99937 / 0.99937 | 0.9355 / 0.9360 | 0.9757 |
| out.weight Fourier R² median (8 freqs) | 0.759 | 0.141 | 0.133 |
| tok.weight Fourier R² median | 0.559 | 0.145 | 0.137 |
| mlp.2.weight rank @99.9% (of 128) | **101** | 128 | 128 |
| attn.out_proj.weight rank @99.9% (of 128) | 73 | — | — |
| QK-logit Fourier R² (8 per head, a/b) | 0.05–0.36 | 0.02–0.12 | 0.02–0.10 |
| V-table Fourier R² median | 0.33–0.49 | 0.06–0.07 | 0.06–0.08 |
| σ² tensor-product R² (289 terms) | **0.959** | 0.114 | 0.044 |
| μ tensor-product R² | 0.981 | 0.100 | 0.127 |
| C_ab8 wrong pairs / margins | 6, margins 0.015–0.61 | 848 | 308 |

Rank follow-ups (grok): exact-z matrix rank @99.9% = **28**; relu(z) rank
@99% = 88, @99.9% = **344**; h1 rank @99.9% = 36; relu(z) energy inside
the 33-dim separable-Fourier column space = 0.918; exact-z energy there =
0.982.

**Two genuine positives.** (1) The coefficient matrices are effectively
rank 8: singular values 0.31, 0.30, 0.29, 0.28, 0.27, 0.25, then a sharp
drop to 0.035, 0.023, ~0.002. The rank-8 factored base program reaches
argmax 0.99945 at **8,960 constants — under the 12,769 lookup at the
z-level**. The decision structure does factor. (2) σ² is a tensor-product
Fourier function (R² 0.959 vs 0.11 / 0.04 for the nulls) and μ likewise
(0.981) — the LayerNorm scale genuinely is simple in the cross-term basis.

**But the correction fails, and it fails in the informative direction.**
The corrected programs are WORSE than the uncorrected base: r8+k8 gives
0.99930 vs 0.99945 (factored base) and 0.99953 (full C_ab8). The shared-
factor correction adds noise that flips more pairs near ReLU boundaries
than it fixes. The reason is in the dictionary fits: the residual's top
factors are explained at R² 0.66–0.85 by the full 330-term dictionary —
but the nulls get the SAME or HIGHER (0.75–0.94 random, 0.68–0.83
shuffled), so the full-dictionary fit is not discriminating: 330 smooth
terms fit any smooth function of (a,b) at that level. The discriminating
test is the sparse version — top 8 dictionary terms per factor — and
there grok collapses to R² 0.04–0.16, no better than the nulls. The
residual's shared factors are NOT simple: they are diffuse combinations
of many dictionary terms, and the residual itself is spread across ~40
directions (rank@99% = 34), not a handful.

**And the size bar is closed by the downstream, definitively.** mlp.2.weight
is full-rank (101/128 at 99.9% energy): the 512→128 linear map is
65,536 incompressible constants, 5× the lookup on its own. The ReLU rank
explosion is the mechanism: the exact-z matrix is rank 28, but relu(z)
is rank 344 at 99.9% — the nonlinearity spreads the computation across
~344 effective dimensions, so no low-rank route through the downstream
exists. QK logits (R² 0.05–0.36) and V tables (0.33–0.49) are not
8-frequency Fourier functions either — the products of embedding
components put content at sum/difference frequencies outside the signal
set, and the embeddings carry 44% of their energy outside the 8 signal
frequencies (tok.weight R² 0.56). The total program, with any exact
downstream, is ~100k constants vs the 12,769 lookup; with the best
measured compressions it stays far above it.

### Nulls (all correctly behaved)

Random/shuffled: fits at chance (R² 0.13–0.14), downstream Fourier R² at
chance (0.13–0.15), QK/V R² at chance (0.02–0.12), σ² tensor R² 0.11/0.04
vs grok 0.96 — the one measurement that IS discriminating. Their
corrections also fail to help (argmax 0.93/0.97, unchanged by correction).
The nulls' high full-dictionary R² is the same non-discriminating artifact
as grok's, which is itself the finding: the dictionary is too rich to
prove simplicity.

### Verdict: Idea 1 FAILS — the residual is not closable, on both bars

Exactness: the best program stays at 0.99953 (6 wrong pairs); the
second-order correction makes it worse (0.99930). Size: the total program
cannot beat the lookup because mlp.2.weight is full-rank and the ReLU
spreads rank 28 → 344. What survives: the coefficient matrices are rank 8
(the decision structure factors to 8,960 z-level constants), and σ²/μ are
tensor-product Fourier functions. The residual 3% is diffuse across ~40
directions and is not a few shared factors — the interaction is not
factorable into (shared scalar) × (per-unit Fourier) with few terms.

### Compute

j1_residual.py: grok 8.3 s, random 6.6 s, shuffled 7.5 s. Rank follow-ups:
~5 s. Idea 1 total: **~30 seconds**.

### Files

- `j1_residual.py` — staged pass with attention weights + LN stats,
  coefficient rank, residual SVD + dictionary fits, downstream
  compressibility, assembled two-stage programs.
- `j1_{grok,random,shuffled}.json` — all numbers above.

---

## Idea 2 — Eat the lottery ticket (sparse subnetwork)

### Question

Cold-2 step 3 found the MLP dense by ablation (~90% of units needed). But
ablation is not the lottery ticket: does a SPARSE subnetwork of the grokked
donor, pruned and retrained, still reach 100% on the task with far fewer
active units per input? If so, eat the sparse network: with H' units the
mask program is H'×33 coefficients, and the total program may beat the
lookup. The hypothesis is that sparsity makes eating EASIER (fewer units,
smaller program).

### Method (`j2_sparse.py`)

Structured unit pruning by importance ||W1[h]||·||W2[:,h]||. Pruned-only
accuracy (no retrain) at H' ∈ {256, 128, 64, 32, 16}. Then prune +
fine-tune descending 128 → 64 → 32 → 16 (same recipe as grokking: AdamW
lr 1e-3, wd 1.0, batch 512, the SAME 30% train split from the checkpoint),
up to 3000 steps each, early stop at test ≥ 0.999; stop at the first H'
that fails. Controls: (b) random re-init of the smallest successful H'
retrained from scratch (5500 steps); (c) prune + retrain the shuffled
donor at the same H'. Extraction from the smallest successful subnetwork:
separable-Fourier fits of its z_h (C_ab8) and of h1 (separable 33 and
tensor-product 289 bases), verified at 100% argmax vs the subnetwork's own
exact logits, with full size accounting vs the 12,769 lookup (exact
downstream, and fitted-h1 variants). Follow-up: tensor-product (289-term)
z-fits for the dense donor and the sparse subnetwork, to test whether
cross-terms close the residual at the z-level.

### Results

| measure | result |
|---|---|
| pruned-only test (no retrain) H'=256 / 128 / 64 / 32 / 16 | 0.615 / 0.272 / 0.108 / 0.045 / 0.026 |
| prune + fine-tune H'=128 | **1.0000 in 250 steps** |
| prune + fine-tune H'=64 | **1.0000 in 250 steps** |
| prune + fine-tune H'=32 | 0.99978 in 250 steps |
| prune + fine-tune H'=16 | **1.0000 in 750 steps** |
| control: random re-init H'=16, 5500 steps | 0.9522 (never groks) |
| control: shuffled donor pruned H'=16, 3000 steps | 0.9964 (never reaches 0.999) |
| sparse H'=16: h1 separable R² med / tensor R² med | 0.9193 / 0.9649 |
| sparse H'=16: z R² med (separable) | 0.9598 |
| sparse H'=16: argmax(z-fit, exact h1) | **0.8940** (dense: 0.9995) |
| sparse H'=16: argmax(fitted h1 + z) | 0.6524 |
| sparse H'=16: tensor-product z-fit argmax / consts | 0.9859 / 4,624 |
| dense: tensor-product z-fit argmax / consts | 0.9996 / 147,968 (5 wrong) |
| sparse H'=16 size: z-fit only / +fitted h1 / total exact downstream / total fitted h1 | 528 / 4,752 / 100,881 / **21,761** |

**The ticket is real — and the hypothesis is backwards.** A 16-unit
subnetwork (3% of the MLP) retrains to 1.0000 in 750 steps, while the
same architecture from a random re-init reaches only 0.9522 in 5500 steps
and the shuffled donor's pruned ticket reaches only 0.9964. The grokked
weights contain a real lottery ticket. But the sparse network is HARDER
to extract from, not easier: its z-fit argmax is 0.8940 (vs 0.9995 for
the dense net) and its fitted-h1 argmax is 0.6524. With 16 units there is
no redundancy to absorb fit error — each unit's residual moves the
output. The separable z-fit R² is only slightly worse (0.9598 vs
0.9696), but the argmax collapses because the downstream has 32× fewer
units averaging the error out. Even the rich tensor-product basis only
reaches 0.9859 on the sparse net (180 wrong pairs) at 4,624 constants.

**The size bar fails anyway.** The best total is 21,761 constants
(fitted h1) vs the 12,769 lookup; with exact downstream it is 100,881.
The single biggest piece is out.weight at 14,464 constants — larger than
the lookup on its own — and its Fourier R² is only 0.76, so it cannot be
compressed exactly. Sparsity shrinks the MLP but the unembedding is the
floor, and no sparsity in the MLP touches it.

**The tensor-product follow-up sharpens Idea 1.** On the dense donor the
tensor-product z-fit (289 terms) reaches R² 0.9702 and argmax 0.9996 —
barely better than the separable fit (0.9696 / 0.9995, 6 wrong vs 5).
Cross-terms add almost nothing: the residual is NOT in the cross-terms.
The residual lives in something the Fourier bases cannot express at any
order tried — the exact attention/LN rational function.

### Verdict: Idea 2 FAILS — on both bars, and the hypothesis inverts

The sparse subnetwork exists (H'=16, 1.0000, real ticket vs random
re-init 0.9522), but it is harder to extract from (argmax 0.8940, not
1.0000) and the program does not beat the lookup (21,761 best case,
floored by the 14,464-constant unembedding). Sparsity helps the network,
not the eating: fewer units means less redundancy, so the same relative
fit error breaks far more pairs.

### Compute

j2_sparse.py: 326 s total (prune-only evals, four fine-tunes, two
controls, extraction). Tensor-product follow-ups: ~8 s. Idea 2 total:
**~5.5 minutes**.

### Files

- `j2_sparse.py` — pruning, fine-tuning, controls, extraction.
- `j2_sparse.json` — all numbers above.
- `donor_sparse_H{128,64,32,16}.pt` — the successful tickets (H'=32 at
  0.99978, the rest at 1.0000).

---

## Idea 3 — A donor with data-dependent control flow (MoE routing)

### Question

Transformers have fixed control flow, which is why round-3 Idea 4's trace
was input-independent. Train a tiny mixture-of-experts donor on a task
where different inputs genuinely need different experts, and eat it as
router-program + expert-programs. The router is a discrete program that
decides which expert runs; each expert is a small network. If the router
is learnable as a small program and the experts are individually eatable,
the composition verifies exactly — and control flow is the structure the
weights DO reveal.

### Method (`j3_moe.py`)

Architecture: MLP-MoE on one-hot(a) ⊕ one-hot(b) (226-dim). Router:
Linear(226→2) + softmax. Experts: 2 × [Linear(226→64), ReLU,
Linear(64→113)]. Task 1: f(a,b) = (a+b)%113 if a even, (a*b)%113 if a
odd — the router must discover parity; each expert learns one operation.
Training: soft mixture + Switch load-balance loss (0.01); the task is
balanced 50/50 by parity, so the load-balance loss is compatible with
perfect parity routing. Early stop at hard top-1 test ≥ 0.999 AND routing
purity ≥ 0.99. Pre-committed fallback: hard top-1 + straight-through +
load-balance. Eating (only if a donor groks+routes): (a) router COLD —
the router logit difference d(a,b) = u[a]+v[b]+c exactly (linear in
one-hots); extract the router program and verify it against the donor's
ACTUAL hard routing on all 12,769 pairs; (b) experts WARM on their routed
subsets — probe each expert module directly as an oracle, search the warm
DSL (eat.py) for a program, verify 100% on held-out pairs within the
subset; (c) composition verified against the FULL donor at 100%, total
size vs the lookup; (d) experts COLD (secondary) — Fourier R² of the
expert tables U/V and W2 rows, and the cold program's argmax vs the
expert on its subset. Null: same MoE on plain (a+b)%113 — the router must
NOT specialize.

### Results — the donor never learned, in five attempts

| attempt | scheme | steps | hard test | soft test | purity |
|---|---|---|---|---|---|
| parity-mul (add if even, mul if odd) | soft mixture | 15,000 | 0.0027 | 0.0039 | 0.533 |
| parity-mul | hard top-1 + ST | 15,000 | 0.0051 | 0.0051 | 0.504 |
| parity-addsub (add if even, sub if odd) | soft mixture | 15,000 | 0.0008 | 0.0001 | 0.531 |
| parity-addsub | hard top-1 + ST | 15,000 | 0.0002 | 0.0002 | 0.504 |
| parity-addsub | soft mixture | 30,000 | 0.0006 | 0.0007 | 0.555 |

Test accuracy at or below chance (1/113 ≈ 0.0088) in every attempt; loss
plateaus at 2.3–2.8 (soft) and 3.1–3.5 (hard). No donor grokked, no router
specialized, so the eating steps (a)–(d) were never reachable. The idea
stops at the prerequisite.

### Diagnostics — the failure is two different failures

Two plain-MLP controls (TinyMLP, hidden 256, same recipe, no MoE)
separate them:

- **Parity-mul is a memorisation trap for this MLP family.** Plain MLP:
  train 1.0000 by step 3,000, test 0.0066 after 15,000 steps — flat.
  It memorises the train pairs perfectly and generalises not at all.
  Multiplication mod 113 conditioned on parity is not grokkable by this
  MLP in 15k steps; the MoE's experts are the same family, so they
  cannot learn it either.
- **Parity-addsub IS grokkable by a plain MLP — just slowly.** Test
  climbs 0.0022 → 0.0094 → 0.0252 → 0.0584 → 0.1666 → 0.2951 → 0.3988
  → **0.4563 at 15,000 steps**, still rising. The task is learnable;
  the MoE is the problem. The soft mixture's cold-start is the
  mechanism: early on both experts are equally bad, so the mixture
  averages two wrong logit vectors, the router gets almost no signal
  (purity drifts only 0.53 → 0.555 over 30,000 steps), and each expert's
  gradient is diluted by the mixture. The hard-ST fallback does not fix
  it — the router's gradient flows only through the selected expert's
  gate value, which is ~0.5 while the router is uniform, so the router
  barely moves (purity 0.5044, identical in both hard runs). The MoE
  learns far slower than the plain MLP (0.0006 vs 0.4563 at comparable
  steps) — the mixture actively harms learning here.

### Verdict: Idea 3 FAILS — at the donor-construction prerequisite; the control-flow hypothesis is UNTESTED, not falsified

No MoE donor learned the task in five attempts (two tasks × two routing
schemes, plus a 30k-step retry), so there is no routing to eat. The
task's falsification condition — "if the router is itself a dense
function that resists extraction" — was never reached, because the router
never learned anything to extract. What would change it: a donor
architecture that groks a conditional task (e.g. a transformer-MoE
backbone, since transformers grok mod-add; or expert pre-training /
router warm-start), or a much longer MoE run. Those are open questions,
not attempted variants; the MoE training problem is now precisely
diagnosed (mixture cold-start + weak router gradient), not mysterious.

### Compute

MoE attempts: 207 s + 273 s + 968 s (the 30k-step retry under host
contention). Plain-MLP diagnostics: ~400 s (parity-mul) + ~750 s
(parity-addsub, contended). Idea 3 total: **~43 minutes** wall, most of
it the 30k-step retry and the contended diagnostics.

### Files

- `j3_moe.py` — MoE model, training (soft + hard-ST fallback), eating
  pipeline (router cold extraction, expert warm search, composition,
  expert cold check), plain-task null.
- `j3_moe.json`, `j3_moe-addsub.json`, `j3_moe-addsub2.json` — the five
  attempts above.
- `donor_moe.pt`, `donor_moe-addsub.pt`, `donor_moe-addsub2.pt` — the
  failed donors (test ≈ 0.001–0.005, kept for the record, not used).

---

## Idea 4 — Weights as heuristic (cold prior + warm verification)

### Question

Neither pure cold nor pure warm: use the weight structure to GUIDE the
probe-to-program search instead of reading it. Take the frequencies,
singular directions, and OV-circuit structure already extracted cold from
the grok donor, and use them to propose candidate programs — e.g. restrict
the search to expressions built from the extracted frequencies — then
verify each candidate by probing the donor exactly as the warm prototype
did. The question: does the cold prior make the warm search faster or
find programs the blind warm search would not? Test it on a donor where
blind probe-to-program search is known to struggle — a two-step
composition, where the true program is 9 nodes and the blind search must
enumerate to size 9. If the cold prior is what makes it work, that is a
real (if hybrid) form of eating the weights.

### Method (`j4_prior.py`, `j4_prior3.py`)

Two donor designs, both 2-layer transformers (d=64, 4 heads, 2 layers),
same grokking recipe as the warm donor (AdamW lr 1e-3, wd 1.0, batch 512,
30% train split, up to 20,000 steps, eval every 500, early stop at test
≥ 0.999), with partial checkpoints every eval (resume-safe — added after
a runtime restart killed the first 2-input run at ~6.5 min with no
checkpoint saved).

- **Design A (2-input):** f(a,b) = (((a+b)%113) * b) % 113, true program
  9 nodes. Cold prior: ridge R² of ~12 candidate intermediates' Fourier
  features against each layer's hidden state at '=' — layer 1 should
  decode s=(a+b)%113. Guided: stage 1 takes the identified intermediate
  P1 as a program (5 nodes); stage 2 enumerates outer programs with P1
  as a leaf (leaves {P1,a,b,0..5,113}, up to size 5), verified against the
  donor's outputs; compose and verify 100% held-out on all 12,769 pairs.
  Blind: the warm prototype's enumeration extended to size 9, streaming
  with on-the-fly signature dedup, 15-minute budget; count candidates
  tried. Nulls: shuffled 2-layer donor.
- **Design B (3-input):** f(a,b,c) = ((a+b)%113 + c) % 113, true program
  9 nodes, on [a, b, c, '='] — a composition of TWO ADDITIONS, each in
  the known-grokkable class (chosen after design A failed: multiplication
  is the hard part). Layer 1 should compute s=(a+b)%113; layer 2 adds c.
  Same cold/guided/blind/null structure, over all 1,442,897 triples.

### Results — no donor grokked, in three attempts

| attempt | design | train set | steps | loss | test |
|---|---|---|---|---|---|
| A | 2-input multiply composition | 3,830 pairs | 20,000 | 0.14–1.1 (bouncing) | **0.0150** (flat at chance the whole run) |
| B1 | 3-input add/add composition | 430,000 triples (30%) | 7,500 (killed) | stuck at exactly chance 4.7275 | 0.009 |
| B2 | 3-input add/add composition | 30,000 triples | 9,500 (killed) | 4.91 → 4.20, plateaued ~4.2–4.3 | 0.009 |

**Design A: memorised, never generalised.** Test sat at 0.0129–0.0164
(chance 0.0088) for all 20,000 steps while the loss fell to 0.14–1.1 —
the model memorised the train pairs and never formed the composition.
This is the same signature as the plain-MLP parity-mul control in Idea 3
(train 1.0, test 0.0066): multiplication mod 113 conditioned on a
computed quantity is a memorisation trap for this family.

**Design B1: could not even memorise.** Loss stuck at exactly chance
(4.7275) for 7,500 steps, test 0.009. Diagnostic (`j4_diag.py`): the
same recipe at d=128 (the warm donor's width) is also stuck — loss
4.72–4.73, train accuracy 0.008–0.012 at 1,500 steps — so width is not
the issue. The diagnosis is the train-set size: 430,000 triples vs
~200k parameters. The warm donor memorised because it saw each of its
3,830 train pairs ~200 times in 1,000 steps; here each triple is seen
~1.8 times in 1,500 steps, and the total information in the train set
(~2.9M bits) exceeds the model's capacity. No memorisation scaffold, so
no circuit ever forms.

**Design B2: memorising far too slowly.** With the train set shrunk to
30,000 triples (memorisable: ~200k bits vs ~800KB of parameters), the
loss does move — 4.91 → 4.20 by step 7,500 — but then plateaus at
~4.2–4.3 for 6,000 steps, test 0.009. The 2-step circuit is the
bottleneck, not the train-set size: forming (a+b)%113 in layer 1 AND
+c in layer 2 simultaneously, by gradient descent from scratch, is far
harder than the 1-step circuit the warm donor forms (memorised in 1,000
steps, grokked at 5,500). Killed at step 9,500 with no sign of a
transition.

No donor grokked, so the cold analysis, the guided search, the blind
search, and the nulls were never reachable. The idea stops at the
prerequisite — like Idea 3.

### Verdict: Idea 4 FAILS — at the donor-construction prerequisite; the cold-prior hypothesis is UNTESTED, not falsified

The comparison the idea was designed to run — guided (cold prior) vs
blind search cost on a composition donor — never happened, because no
composition donor could be built. Two designs, three attempts, zero
grokked donors. What would change it: a donor architecture that groks a
multi-step task (e.g. a transformer-MoE backbone, expert pre-training /
router warm-start, a much longer run, or a curriculum that groks the
first step before the second is introduced). Those are open questions,
not attempted variants. The failure is now precisely diagnosed in both
forms: multiplication composes into a memorisation trap, and two-step
addition composes into a circuit that gradient descent does not form in
20k steps under this recipe.

### Compute

Design A: 1,695 s for the completed 20,000-step run, plus ~6.5 min for
the first attempt killed by a runtime restart (no checkpoint — the
incident that motivated partial checkpoints). Design B1: ~8 min (killed
at 7,500 steps). Diagnostic: ~4 min. Design B2: ~10 min (killed at 9,500
steps). Idea 4 total: **~55 minutes** wall.

### Files

- `j4_prior.py` — design A (2-input multiply composition): 2-layer
  donor, cold analysis, guided stage-2, blind size-9 search, shuffled
  null. Never reached past training.
- `j4_prior3.py` — design B (3-input add/add composition), with
  `--ntrain` / `--tag` arguments; same pipeline over all triples.
- `j4_diag.py` — the d=128 stuck-at-chance diagnostic.
- `j4_prior.json` — design A: 20,000 steps, test 0.0150.
- `j4_run.log`, `j4_prior3_run.log`, `j4_prior3_30k_run.log` — the three
  training trajectories.
- `donor_2layer.pt`, `donor_2layer_partial.pt` — design A donor (test
  0.0150, kept for the record, not used).
- `donor_3in_partial_prior3_30k.pt` — design B2 partial (step 9,500).

---

## Overall verdict: cold eating is NOT figured out — and the block has moved

All four round-3 ideas failed, each at a different layer:

| idea | target gap | outcome |
|---|---|---|
| 1 — second-order symbolic | residual 3% | **Fails.** Correction makes it worse (0.99930 vs 0.99945); mlp.2.weight full-rank, ReLU spreads rank 28 → 344; total ~100k constants vs the lookup. |
| 2 — lottery ticket | sparse subnetwork | **Fails.** Ticket is real (H'=16, 1.0000) but harder to eat (argmax 0.8940); best total 21,761 constants, floored by the 14,464-constant unembedding. |
| 3 — MoE control flow | data-dependent routing | **Fails at the prerequisite.** No MoE donor learned in five attempts; hypothesis untested, not falsified. |
| 4 — cold prior + warm search | guided search on a composition | **Fails at the prerequisite.** No composition donor grokked in three attempts; hypothesis untested, not falsified. |

**The single sharpest remaining block has moved.** It is no longer only
an extraction block — it is now also a DONOR-CONSTRUCTION block. Ideas 1
and 2 show that when a donor DOES grok, its computation is distributed
and incompressible: the interaction between units, between a and b, and
between mask and values cannot be factored into an exact program shorter
than the behaviour table. Ideas 3 and 4 show that the structures that
WOULD make cold eating possible — a donor with discrete control flow, a
donor with a grokked multi-step intermediate — do not arise by gradient
descent on these tasks under the bounded recipe. The two failures compose
into one statement: gradient descent builds computation in a form that is
either (a) distributed and incompressible (the grokked 1-layer donor), or
(b) unlearnable in the discrete/compositional form we need (MoE routing,
two-step composition). There is still no known static representation of a
gradient-trained network's computation that is both exact and shorter
than its behaviour table, and now there is also no known way to train a
donor whose computation HAS such a representation.

**What survives from this round (real, measured):** the coefficient
matrices of the grokked donor are effectively rank 8 (8,960 z-level
constants, under the lookup at the z-level); σ² and μ are tensor-product
Fourier functions (R² 0.959 / 0.981); a 16-unit lottery ticket retrains
to 1.0000 while a random re-init reaches only 0.9522; the MoE failure is
precisely diagnosed (mixture cold-start + weak router gradient); the
composition-donor failure is precisely diagnosed (multiplication is a
memorisation trap; two-step addition is a circuit gradient descent does
not form in 20k steps). None of these compose into an eating method.

**What would change the verdict:** a donor architecture that groks a
conditional or multi-step task (transformer-MoE backbone, expert
pre-training / router warm-start, a curriculum that groks one step
before introducing the second, or a much longer run); a donor trained to
be discrete AND trainable (Idea 3's open problem, still open); or a
training method that produces a discrete representation by construction
rather than by extraction. Warm eating still works — it eats behaviour,
not weights. Cold eating is not figured out.

### Total compute, round 3

Idea 1: ~30 s. Idea 2: ~5.5 min. Idea 3: ~43 min. Idea 4: ~55 min.
**Round 3 total: ~1 hour 45 minutes** wall (host heavily contended with
the replay-dreaming build throughout Ideas 2–4).
