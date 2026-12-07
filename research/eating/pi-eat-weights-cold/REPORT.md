# Cold weight extraction: first falsifiable experiment (route B)

Standalone prototype in `~/workspace/pi-eat-weights-cold/`. CJ3 untouched,
no Pi life/suite/frontier run, no push/merge/deploy. All commands run with
`env -u PYTHONNOUSERSITE python3` (torch 2.15.0+cpu).

## Question

Can Pi eat a trained model's **weights** — recover a program from the weight
file alone, without running the donor during extraction? This is route B
from the December 2026 deep-research report
(`~/workspace/research_notes/eating-llm-weights-20261207-0233/report.md`
§6): MLP key–value extraction filtered by a random-matrix null. The warm
route already works (a grokked mod-113 donor's *behaviour* was eaten into
`((a+b)%113)`, 5 nodes, 100% held-out — see
`~/workspace/pi-eat-weights-prototype/REPORT.md`), but it never read the
weights. This experiment reads the weights and nothing else during
extraction; the donor is run only afterwards, for verification.

## Verdict

**Cold extraction FAILS on this donor — and the failure is diagnosed
precisely, in three places.** The weights give up real, verified structure
(frequencies, RMT deviations, circuit structure, 86% of the donor's logit
shape), but they do not give up a program that reproduces the donor
exactly. The three breaks are:

1. **The symbolic translation is degenerate.** The Fourier-argmax program
   `argmax_c Σ A_k cos(2πk(a+b−c)/113)` is correct for *any* non-empty
   frequency set with positive amplitudes — a theorem for prime 113, not an
   empirical finding — so argmax verification cannot discriminate
   weight-derived frequencies from random ones. Random frequencies also
   score 100%. Mod-113 cannot falsify cold extraction by argmax.
2. **The amplitudes are not in the OV circuit.** The cold OV amplitudes peak
   sharply at frequency 7 (1.00 vs 0.03–0.18 elsewhere); the donor's true
   logit amplitudes are near-uniform (0.05–0.19). Unit amplitudes beat OV
   amplitudes on logit correlation (0.86 vs 0.62). The amplitudes are set
   downstream, by the MLP — and the MLP's amplitude-setting is not readable
   by key–value analysis.
3. **The computation lives in the MLP's nonlinearity.** The attention-only
   circuit reconstruction scores **1.48%** vs the donor. The MLP key–value
   pairing shows no signal (match 0.109 vs 0.127 shuffled, 0.143 random).
   The products that make `a+b` are computed by the ReLU composition, and
   no linear circuit analysis can read them.

The cold reading is real — it is a *reading*, not an *eating*. The weights
give up their Fourier signature; the program that reproduces the donor
exactly cannot be derived from the weights alone on this donor.

## Setup

- **Donor:** the grokked mod-113 donor from the warm prototype
  (`~/workspace/pi-eat-weights-prototype/donor_grok.pt`, ~1 MB): 1-layer
  transformer, d=128, 4 heads, mlp 512, sequence `[a, b, '=']`, predicts
  `(a+b)%113` at `=`; 100% test accuracy. Ground truth program is exactly
  `((a+b)%113)`; the literature says a grokked mod-113 model implements a
  Fourier-multiplication circuit. All 113×113 = **12,769** pairs probed.
- **Cold rule (auditable):** `cold.py` loads only weight tensors and does
  linear algebra on them (SVD, Fourier, matrix products, bilinear forms).
  It never instantiates the model, never runs a forward pass, never
  evaluates the donor on any input. `verify.py` is the only script that
  runs the donor, and only to compare extracted programs against donor
  predictions. `circuit.py` re-implements the forward pass as explicit
  tensor ops on the weights (replication check only — it never calls
  `model.forward()`).
- **Acceptance (not relaxed anywhere):** the extracted program must match
  the donor at **100% on held-out probes** (every probe is held-out here,
  because extraction saw no donor output at all) **and** beat the
  shuffled-pair baseline.

## What the weights give up cold (real structure)

### A1 — Embedding Fourier: 8 frequencies above the random null

Token embedding rows 0..112, DFT along the token axis. Signal frequencies
(energy above the max of 20 random embeddings): **[5, 7, 11, 14, 21, 37, 38,
46]**, carrying **55.9%** of non-DC energy. Top frequency 7 at 9.0%.
Random null max per-frequency energy: 2.34%.

The warm diagnostic (`diag.py`, §Diagnostics) shows the donor's true logit
amplitudes are concentrated on 7 of these 8 (5, 7, 11, 21, 37, 38, 46).
Frequency **14 is a false positive**: its embedding energy (2.36%) sits
0.02 points above the null max (2.34%), and its true logit amplitude is
0.001 — nothing. The cutoff is threshold-sensitive at the margin; 7
frequencies are solid, 1 is marginal.

### A2 — Singular values vs Marchenko–Pastur: strong signal

| matrix | top SV | MP edge | random max SV | # above edge | energy frac above |
|---|---|---|---|---|---|
| tok | 1.471 | 0.906 | 0.925 | 10 | 0.460 |
| in_proj (QKV) | 13.023 | 2.059 | 2.041 | 5 | **0.961** |
| out_proj | 0.445 | 0.333 | 0.337 | 14 | 0.600 |
| mlp_up | 1.845 | 1.198 | 1.196 | 24 | 0.736 |
| mlp_down | 1.253 | 0.819 | 0.822 | 24 | 0.669 |
| out (unembed) | 4.698 | 3.059 | 3.129 | 13 | 0.783 |

The RMT filter works: the top singular directions carry most of the energy
(in_proj 96%), and random matrices of the same shape/scale put ~0 singular
values above the edge. The bulk is noise; the signal is a small deviation
from the random null — exactly as the research predicted.

### A4 — Attention circuits in the Fourier basis: real structure

- **OV circuit** `M_OV = W_out W_O W_V W_E` (113×113): diagonal
  (frequency-preserving) energy fraction **0.338 vs 0.045 random null
  max**. Dominant frequency **7** (0.220 of diagonal energy), then 38
  (0.041), 21 (0.039), 11 (0.017), 46 (0.012), 5 (0.006).
- **QK scores** per head (query `=` vs keys a/b): each head detects a
  **different** frequency — head 0 → 21, head 1 → 11, head 2 → 5,
  head 3 → 38. The classic grokking circuit: one frequency per head.

### Replication check: the circuit understanding is exact

Re-implementing the full forward pass from weights (`circuit.py`,
`use_mlp=True`) reproduces the donor's argmax on **100%** of pairs with
max logit difference **8.67e-06** (float32 vs float64 rounding). The Q/K/V
split, head layout, and LayerNorm placement are all correct — so the cold
analyses above rest on a verified understanding of the architecture.

## What the weights do NOT give up

### A3 — MLP key–value pairs: no signal (the Geva route fails here)

For each of 512 MLP neurons: the key's dominant frequency (projected onto
the embedding Fourier directions, γ-scaled for the ln1 gain) vs the value's
dominant frequency (DFT of `W_out v_i` over the vocabulary):

| measure | value |
|---|---|
| match frac (key freq = value freq) | **0.109** |
| shuffled pairing | 0.127 |
| random weights | 0.143 |
| mean key energy in Fourier subspace | 0.128 (≈ 16/128 = 0.125 chance) |
| mean value energy in Fourier subspace | 0.128 (≈ chance) |

The matching fraction is **at or below** both nulls. MLP keys and values
do not pair a Fourier key with a Fourier value. The Geva key–value unit
is not where this donor's computation lives.

### Translation T0/T1 — the Fourier program verifies at 100%, vacuously

| program | vs donor | vs truth |
|---|---|---|
| T0 unit amps, F from weights | **1.0000** | 1.0000 |
| T1 OV amps, F from weights | **1.0000** | 1.0000 |
| all-freq baseline (exact delta) | 1.0000 | 1.0000 |
| random-freq baseline #0 | 1.0000 | 1.0000 |
| random-freq baseline #1 | 1.0000 | 1.0000 |
| random-freq baseline #2 | 1.0000 | 1.0000 |
| shuffle-ov T0 / T1 | 1.0000 | 1.0000 |
| random weights: extraction | **abstains** (no frequencies above null) | — |

**Theorem (why this is vacuous).** For prime p=113, any non-empty set of
frequencies F with positive amplitudes gives
`argmax_c Σ_{k∈F} A_k cos(2πk(a+b−c)/113) = (a+b) mod 113` for every (a,b):
at c=(a+b)%113 every term is 1, attaining the global maximum ΣA_k, and
another c′ ties only if k(a+b−c′)≡0 (mod 113) for all k∈F, which forces
c′≡a+b since gcd(k,113)=1. The form guarantees the answer; the weights'
frequencies are not load-bearing. The random-frequency baselines confirm
it empirically. **Mod-113 cannot falsify cold extraction by argmax** — the
verification has no discriminating power on this donor.

### Translation T2 — attention-only circuit reconstruction: 1.48%

Reconstructing the donor from weights with the MLP ablated (attention +
LayerNorms + unembedding, all weight-derived) scores **1.48%** (189/12,769)
vs the donor, logit correlation **0.03**. The attention circuit alone
captures almost nothing. The MLP is where the computation lives — and the
MLP is the part no linear cold analysis can read.

## Diagnostics: where the amplitudes and the residual live

`diag.py` measures the donor's *true* logit structure (warm, diagnostic
only — it tells us what the cold extraction should have recovered):

- The donor's logits are a Fourier sum over **7 frequencies** (5, 7, 11,
  21, 37, 38, 46) with **near-uniform amplitudes** (fractions 0.05–0.19).
  Phase ≈ 0 (pure cosines).
- **OV amplitudes are wrong:** they peak at 7 (1.00) and underweight 5
  (0.03), 11 (0.08), 46 (0.05). The OV circuit transmits frequency 7
  dominantly, but the final logits have uniform amplitudes — the amplitudes
  are equalised downstream, by the MLP.
- **Logit correlation** (extracted program's logit vector vs donor's,
  per-pair, centred): T0 unit **0.863**, T1 OV **0.623** (worse — the OV
  amplitudes actively hurt), random frequencies **0.139**. Even with the
  TRUE amplitudes, correlation is only **0.965**: the donor's logits depend
  on (a,b) beyond s=(a+b)%113 (within-s variance 0.22 on a ~2.5 logit
  scale) — a residual no function of (s−c) alone can capture. That residual
  is the attention-pattern + MLP + LayerNorm composition.
- So the logit-level test *does* discriminate (0.86 true vs 0.14 random):
  the frequencies carry real information about the donor's computation.
  But 0.86 is not 1.00, and it is a *reading* of logit shape, not a program
  that reproduces the donor.

## Null controls (all correctly behaved)

| null | result |
|---|---|
| Random weights (same shapes/scales) | A1 finds **no** frequencies (abstains); A2 puts 0–1 SV above MP edge (finite-size noise, ≤1.8% energy); A3 abstains; A4 OV diag 0.008 (vs 0.338 true). Extraction correctly finds nothing. |
| Shuffled MLP pairings | A3 match 0.127 vs true 0.109 — indistinguishable, because there is no pairing signal to break. The null is moot: the Geva route already fails on the true weights. |
| Shuffled OV circuit (permute out_proj columns) | A4 OV diag collapses 0.338 → **0.043**, at the random null max (0.045). The OV signal is destroyed, exactly as designed. (Its T0/T1 programs still score 100% — which is further proof the argmax verification is vacuous, not that the shuffle failed.) |

## Verdict, restated

Cold extraction fails on this donor, and the failure is localised:

| component | cold-readable? | evidence |
|---|---|---|
| frequencies (which k) | **yes** (7/8, 1 marginal FP) | A1 vs random null; true logit amps confirm 7/8 |
| RMT signal (top singular directions) | **yes** | A2: in_proj 96% energy above MP edge |
| attention circuits (per-head freq, OV transmission) | **yes** | A4: OV diag 0.338 vs 0.045; QK heads 21/11/5/38 |
| MLP key–value pairing | **no** | A3: 0.109 vs 0.127 shuffled, 0.143 random |
| logit amplitudes | **no** | OV amps wrong (peaked at 7); true amps uniform, set by MLP |
| (a,b)-specific residual | **no** | within-s variance 0.22; true amps only reach 0.965 corr |
| symbolic program (Fourier argmax) | **degenerate** | any frequency set scores 100% (theorem + baselines) |
| circuit program (attention-only) | **no** | 1.48% vs donor; MLP is essential |

The nonlinearity wall: the donor's computation is Fourier features (linear,
readable) → attention routing (partly readable) → MLP ReLU (creates the
products that ARE the answer, unreadable by any linear analysis). Reading
the features is not eating the computation.

## Next steps

1. **A donor where the content is in the weights and the form cannot
   supply it.** E.g. an arbitrary mapping (a fixed random permutation, or a
   learned substitution): the program must encode the mapping, only the
   weights contain it, and the shuffle null would bite. The MLP key–value
   pairs would be the natural carriers — and this donor would test them
   where they matter, rather than on a task whose group structure makes
   every program form trivially correct. (Note: for arbitrary content the
   extracted program is a lookup, not a compression — it would demonstrate
   content transfer, not compression.)
2. **Second-order analysis of the MLP.** The products live in the MLP's
   ReLU composition. A quadratic/Hessian analysis of the MLP around the
   operating point could in principle read the pairwise products of
   Fourier features — the amplitudes and the (a,b)-residual. This is the
   remaining cold route for this donor; it was not attempted here.
3. **D-RASP faithful reparameterisation (research approach C).** Compile
   the whole network into a symbolic program rather than reading pieces —
   the only demonstrated end-to-end weights→program pipeline, and the
   principled answer to the nonlinearity wall. Requires a
   length-generalis­ing donor, not a memorising one.

## Reproduce

```
cd ~/workspace/pi-eat-weights-cold
env -u PYTHONNOUSERSITE python3 cold.py                         # true donor
env -u PYTHONNOUSERSITE python3 cold.py --transform shuffle-ov --out programs_shuffle-ov.json
env -u PYTHONNOUSERSITE python3 cold.py --transform random --out programs_random.json
env -u PYTHONNOUSERSITE python3 verify.py                       # warm verification only
env -u PYTHONNOUSERSITE python3 diag.py                         # warm diagnostic only
```

## Files

- `cold.py` — cold extraction only: A1 embedding Fourier, A2 SVD vs MP,
  A3 MLP key–value matching, A4 attention circuits, T0/T1 translation.
  `--transform` builds the null weight sets (shuffle-mlp, shuffle-ov,
  random). Never instantiates the model or runs a forward pass.
- `circuit.py` — forward-pass re-implementation as explicit tensor ops on
  the weights (replication check + MLP ablation). Never calls
  `model.forward()`.
- `verify.py` — warm verification only: donor predictions on all 12,769
  pairs, Fourier program match rates, baselines, circuit replication and
  ablation, logit correlations.
- `diag.py` — warm diagnostic only: the donor's true logit amplitudes per
  frequency, within-s variance, T0/T1/true-amp logit correlations.
- `model.py` — TinyTransformer definition (copied from the warm prototype's
  train_donor.py) for verification only.
- `programs.json`, `programs_shuffle-ov.json`, `programs_random.json` —
  extracted programs + diagnostics.
- `test_search.py` is not present here; the warm prototype's
  `test_search.py` covers the search unit test.

## Compute

- Cold analysis + all null extractions: ~1 s each. Verification: ~11 s
  (includes circuit replication + ablation). Diagnostic: ~7 s. Total host
  compute for this prototype: **under 1 minute** (the donor checkpoint was
  reused from the warm prototype; its 435 s grokking training is not
  counted here). Host: 1.5-CPU quota, 7.7 GiB RAM; torch threads capped
  at 2.

## Limitations (honest)

- One donor, one task, one architecture. Mod-113's group structure makes
  the Fourier-argmax verification vacuous — the negative is about this
  donor/form pair, and the diagnosis says *which* donor/form would test
  cold extraction properly (next step 1).
- The MLP key–value analysis projects keys onto the embedding Fourier
  basis with a γ-scaled (ln1 gain) approximation; LayerNorm's per-token
  normalisation is input-dependent and is not modelled exactly. If the
  MLP's Fourier structure lives in the normalised space in a way this
  projection misses, A3 could understate it — but the match fraction being
  *below* the shuffled null leaves no room for a pairing signal of any
  size the test could detect.
- The OV amplitudes are diagonal energies of a 2D Fourier transform; the
  full complex coefficients (phases) were not used in the translation.
  Phases are ~0 in the donor's true logits, so this is unlikely to be the
  gap — the gap is the amplitudes and the residual, both traced to the MLP.
- No weights were read from a real LLM. The cold problem for a frontier
  model is untouched, here and in the literature.
