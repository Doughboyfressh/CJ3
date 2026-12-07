# Round 7 — cold/warm eating of a REAL pretrained model (SmolLM-135M)

**Directory:** `~/workspace/pi-eat-weights-novel-6/`
**Date:** 2026-12-07
**Verdict: COLD EATING OF A REAL PRETRAINED MODEL WORKS — on one slice, and fails on the other for a precisely named reason.**
Warm-eat: PASS on both slices. Cold-eat (probe-oracle): PASS on nextnum (62/62, exact program verified against the model), FAIL on by10 (oracle 56–59/61 at every layer tried; synthesis None). Mind-use: the eaten program imports, verifies, and composes in Mind — but no transfer task requires it, because the program is trivial.

---

## 1. Model identity

| | |
|---|---|
| Model | `HuggingFaceTB/SmolLM-135M` |
| Snapshot (revision) | `1d461723eec654e65efdc40cf49301c89c0c92f4` |
| Architecture | LlamaForCausalLM, 30 layers, hidden 576, 9 heads, 3 KV heads, intermediate 1536, vocab 49152, max_pos 2048 |
| Parameters | 134,515,008 |
| `model.safetensors` | 538,090,408 bytes, sha256 `c7a387d6fe81ca6dd304aeb809bda3932ff1bbef3ca41c9484502f2f448dc093` |
| `config.json` | 724 bytes, sha256 `a1fe6f43e20f7a6c6dbc6380222af9526b5cef262446391a281c038249e3e3b7` |
| `tokenizer.json` | 2,104,556 bytes, sha256 `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c` |
| `merges.txt` | 466,391 bytes, sha256 `0b54e8aa4e53d5383e2e4bc635a56b43f9647f7b13832d5d9ecd8f82dac4f510` |
| `vocab.json` | 800,662 bytes, sha256 `82b84012e3add4d01d12ba14442026e49b8cbbaead1f79ecf3d919784f82dc79` |

Full per-file hashes (including the ONNX variants, which were downloaded but not used) in `r7_model.json`. Download 494.0 s; load 9.4 s (CPU, float32). GPT-2 fallback not needed. Environment: torch 2.15.0+cpu, transformers 5.26.0, safetensors 0.8.0, `PYTHONPATH=$HOME/.local/lib/python3.12/site-packages`, `OPENBLAS_NUM_THREADS=1`.

---

## 2. Finding a closed task where the model is exact

Greedy decode, fixed prompt formats, a few hundred examples per task, three probe rounds (`r7_probe*.json`).

### Probe 1 (n=300 each unless noted)

| task | accuracy |
|---|---|
| nextnum (`"a a+1 a+2 a+3"` → `a+4`) | **292/300 = 0.9733** |
| add1_spaced | 26/300 = 0.0867 |
| add1_bare | 16/300 = 0.0533 |
| mul1_bare | 16/300 = 0.0533 |
| add2_bare | 1/300 = 0.0033 |
| sub1_bare | 0/300 |
| copy_word (n=200) | 0/200 |
| rev3 | 0/300 |
| mod113 (n=200) | 0/200 |

Smoke test: `"2+3="` → `"10"` (wrong); `"1 2 3 4"` → `" 5 6 7"`.

### Probe 2

| task | accuracy |
|---|---|
| nextnum3 | 290/300 = 0.9667 |
| step2 | 245/300 = 0.8167 |
| alpha | 203/300 = 0.6767 |
| add1_fewshot | 77/300 = 0.2567 |
| copy_rep (n=200) | 28/200 = 0.14 |
| inc_arrow | 8/300 = 0.0267 |
| nextnum_comma | 0/300 |

### Probe 3

| task | accuracy |
|---|---|
| **by10** (`"10k 10k+10 10k+20 10k+30"` → `10k+40`) | **300/300 = 1.0000** |
| **nextnum_le61_fresh** (fresh seed, a ≤ 61) | **300/300 = 1.0000** |
| nextnum_1digit | 100/100 = 1.0 |
| alternation (n=200) | 117/200 = 0.585 |
| doubling (n=200) | 102/200 = 0.51 |
| days | 47/300 = 0.1567 |
| numwords | 39/300 = 0.13 |
| months | 0/300 |

### Error structure (honest residuals, not hidden)

- nextnum errors are **all** at starts 62 (5×) and 63 (3×) — the model repeats the sequence (`"62 63 64 65"` → `" 64 65 6"`).
- nextnum3 errors at 64 (7×) and 77 (3×, hex-like `"7a 7b"`).
- step2 errors fall back to step-1 continuation.
- Tokenization ruled out as the cause: every number splits into single digits, space = token 216.

### Chosen slices (defined before extraction)

1. **by10 (primary)** — the FULL task is exact: prompt `"10k 10k+10 10k+20 10k+30"` → `10k+40`, k in 0..60 (61 inputs). No subsetting needed; coverage 100% of the task as posed.
2. **nextnum a ≤ 61 (secondary)** — a subset, exact, verified on a FRESH 300-sample set with a different seed. The boundary (61) was found post-hoc from probe-1 failures at 62/63, with no independent rationale found — reported honestly. Full-task accuracy is 292/300; the eaten program covers the a ≤ 61 subset only. Model errors outside the slices are residuals, not hidden: nextnum full task 292/300, add1 ~5–9%, everything else near 0%.

---

## 3. Warm-eat the slices — PASS (both)

Enumerator reused from round 5 (`../pi-eat-weights-novel-4/r5_common.py`, `search` with the require_vars guard). Results in `r7_warm.json`, `r7_warm2.json`.

| slice | program | nodes | candidates | fresh model verification |
|---|---|---|---|---|
| by10 | `(last + 10)` | 3 | 9 (const 10 in set); without it `(last + (5 + 5))`, 5 nodes, 116 candidates; k-form `(2 * (5 * (k + 4)))`, 7 nodes, 307,135 candidates | **61/61** |
| nextnum ≤ 61 | `(a + 4)` | 3 | 7 | **62/62** |

Nulls (both slices): shuffled outputs → None (547,869 tried); shuffled-model (lm_head rows permuted, seed 123) → None (547,869 tried; only 22/61 outputs parseable as ints).

---

## 4. Cold-eat the slices — nextnum PASS, by10 FAIL

### 4.1 Hidden-state capture and probe layer curve

Capture: 2,042 counting-sequence prompts (steps 1/2/5/10 mixed), final-position hidden states at layers [0, 5, 10, 15, 20, 25, 29]; verification prompts (61 by10 + 62 nextnum) explicitly excluded from probe training. Majority-class baselines: last_ones 0.1121, last_tens 0.1151, last_hundreds 0.406, next_ones 0.117, next_tens 0.1161, next_hundreds 0.4074. MLP probes (hidden 128, 2000 steps, held-out n≈408), `r7_cold_probes.json`:

| layer | last ones / tens / hundreds | next ones / tens / hundreds |
|---|---|---|
| L0 | 1.0000 / 0.5134 / 0.8729 | — |
| L5 | 1.0000 / 1.0000 / 1.0000 | 0.9218 / 0.9487 / 0.9951 |
| L10 | 1.0000 / 1.0000 / 1.0000 | 0.9756 / 0.9731 / 0.9976 |
| L15 | — | 0.9804 / 0.9584 / 0.9951 |
| L20 | — | 0.9976 / 0.9780 / 0.9976 |
| L25 | — | — / 0.9535 / — |
| L29 | — | 0.9780 / 0.9413 / 1.0000 |

Mechanistic note: the pre-generation hidden state contains the last number fully from L5, but the answer's trailing digits are computed DURING generation (next_tens declines in late layers) — the model predicts the first answer token, then conditions on it. L0 last_ones 1.0 is trivial (the final token IS the ones digit).

### 4.2 nextnum — COLD PASS (first cold eating of a real pretrained model)

`r7_cold2.json`, nets in `r7_oracle_nets.pt`. L5 last-digit probes retrained, all three 1.0000 held-out.

- Oracle (probe-decoded last → +1): **62/62 (1.0)**.
- Synthesis: `(last + 1)`, 3 nodes, 4 candidates.
- Verify vs model: **62/62**. Verify vs truth: **62/62**.

### 4.3 by10 — COLD FAIL (diagnosed, three attempts)

| attempt | oracle | synthesis |
|---|---|---|
| L5, original probes (`r7_cold2.json`) | 56/61 (0.918) — ones 1.0, tens 1.0, **hundreds 0.918** (5 errors, all hundreds digit) | None (795,813 tried, 19,216 distinct) |
| L5, augmented hundreds probe (`r7_cold4.json`) | 58/61 (0.9508), failed k = [39, 47, 52] | None (795,813 tried) |
| L10, augmented probes (`r7_cold5.json`) | 59/61 (0.9672), failed k = [47, 49] | None |
| L20, augmented probes (`r7_cold5.json`) | 56/61 (0.918), failed k = [15, 34, 35, 37, 44] | None |

**Diagnosis (tested, not guessed).** The 5 original failures are at k = 47, 49, 52, 56, 57 — true lasts 500, 520, 550, 590, 600, all hundreds digit 5 or 6, decoded as 4, 6, 4, 3, 4 (`r7_cold3_diag.json`). Hypothesis: distribution shift in probe training — step-10 probe examples used random starts 0..600, so lasts 500–630 are rare (~6% of training points) and the by10 verification lasts are all ≡ 0 mod 10. **Fix attempted:** pattern-level augmentation — 580 new step-10 training points with lasts 500–990 (by10-pattern starts k 61..96 plus arbitrary starts 470..960). The augmentation rule is pattern-level, not per-error: verification prompts (by10 k 0..60, nextnum a 0..61) were never in training. Result: oracle improved 56/61 → 58/61 at L5, but k=47 and 52 still fail and k=39 newly fails (retraining moves the boundary). At L10 the best is 59/61; at L20, 56/61. So the hundreds digit of the last number, for by10-pattern inputs, is **not reliably decodable from any probed layer**, even though every probe is 1.0000 held-out on its own training distribution. This is the round-5 lesson repeated on a real model: exact-match synthesis needs a PERFECT oracle, and the probe generalises within its training distribution but not onto the verification distribution for this digit.

**Grey-box honesty (carries forward from round 5).** Probe-oracle reads hidden states via a forward pass — it never uses input-output behaviour as supervision for the intermediate, but strict cold (weights only, no forward pass) is NOT what this tests; the report says so explicitly.

---

## 5. Use it in Mind — pipeline works, no capability gap

Driver `r7-minduse.pi` (copy of the word-reuse package's driver with an `evaluate4` mode for 4-lists), binary `out/r7-minduse` in `~/workspace/CJ3-reuse` (worktree at 282f5e8, unchanged), runner `r7_minduse.py`, results in `r7_minduse_out/` (`results.json`, `depth-check.json`, `curriculum.json`, `setup.json`). Eaten word imported as `L I ite == len p0 4 + last p0 1 // 1 0` (decoy: `+2`). Transfer domain = exactly the certified slice (starts 0..61, 62 four-lists); practice 16, validation 12, audit 34. Arms mirror the reuse package: none / heed / import / both / wrong_word.

- Imported word == law (`last+1`) on **62/62** domain lists.
- All 25 rows audit **34/34**. No row fails.
- sort: none `(1 + last(x))` effort 54 → import `w1(x)` effort 16, both `w1(x)` effort 17. Import gives a 3.4× effort reduction.
- increment: both finds the composed pair `w1(w0(x))` (Heed's map+1, then the eaten word), effort 68, audit 34/34; depth-check at size 6 also `w1(w0(x))`, full 62/62. **But** the none arm solves increment directly with `(2 + last(x))` at effort 64 — cheaper than the pair. The wrong-word arm solves it too (`w1(x)` with the decoy `last+2` is the right answer here, effort 19).
- reverse: all arms `head(tail(x))`, effort 25–28 (on consecutive lists `x[1] = x[0]+1`, so this is trivially correct). checksum: none 165, import 176, both 201 — import does not help. unrelated: constant `3`, effort 4, all arms.
- List curriculum: identical with import off vs on — no task changes.

**Verdict for this direction:** the pipeline works end-to-end (eat → import → compose → solve, with audits), but **no transfer task requires the word**. Mind solves every task directly because `(last+1)` is a 3-node program well within Mind's own search (size 4, cap 20,000). This is the difficulty predicted at the start of the round, now measured: the reuse package's word was a complex guarded quadratic Mind could not find directly; the real model's eaten word is trivial. The import buys an effort reduction on one task (sort, 54→16), not a capability gain.

---

## 6. Verdicts

| direction | verdict |
|---|---|
| Get a real model | PASS — SmolLM-135M downloaded, loaded, hashed. |
| Find an exact closed task | PASS — by10 exact on the full task (300/300); nextnum exact on the a ≤ 61 subset (fresh 300/300), boundary post-hoc, stated honestly. |
| Warm-eat | PASS — both slices, 100% fresh verification, nulls clean. |
| Cold-eat (probe-oracle) | **MIXED — nextnum PASS (62/62, exact program), by10 FAIL (oracle 0.92–0.97 at L5/L10/L20, synthesis None).** |
| Use in Mind | PIPELINE PASS, CAPABILITY GAP ABSENT — word imports, verifies 62/62, composes as `w1(w0(x))` with full audit, but Mind solves all transfer tasks without it. |

**Overall verdict:** cold eating of a real pretrained model is demonstrated, not merely warm eating: a program was extracted from hidden states (never from input-output behaviour as supervision for the intermediate) and verified exact against the model. The demonstration is on a trivial slice — a 3-node program Mind could find on its own — so it proves the extraction route on real weights, not a capability gain. The by10 failure is the more informative half: it is the first time the probe-oracle route has failed on a real model for a reason that is not "no intermediate decodable" (the intermediate IS decodable at 1.0 held-out) but "the probe does not generalise onto the verification distribution for one digit". That is a sharper, more specific block than rounds 4–5 produced.

**Sharpest remaining block (named precisely): PROBE GENERALISATION ONTO THE VERIFICATION DISTRIBUTION FOR THE HUNDREDS DIGIT.** On by10-pattern inputs, the L5/L10/L20 hidden state does not separate the hundreds digit of the last number reliably enough for exact synthesis: held-out probe accuracy on the training distribution is 1.0000, but oracle accuracy on the 61 verification prompts is 0.918–0.967 depending on layer and training mix, with errors concentrated at lasts 500–630. Pattern-level augmentation (580 points, lasts 500–990) improved L5 from 56/61 to 58/61 and L10 reached 59/61, but no layer reached 61/61. The block is no longer "can a probe decode the intermediate" (yes, at 1.0 held-out) and no longer "can synthesis use a perfect oracle" (yes — nextnum). It is: **the probe's decision boundary for one digit does not transfer to the verification distribution, and exact synthesis has zero tolerance for the resulting 2–5 errors.**

**What would change the verdict:**
- A by10 cold PASS: any probe (any layer, any training mix, any probe architecture) that decodes all three digits at 61/61 on the verification prompts, with synthesis finding `(last+10)` and verifying 61/61 vs the model. The most promising untried lever is a probe trained ONLY on by10-pattern data (starts ≡ 0 mod 10, wide range) rather than mixed-step data — untested, cheap.
- A capability-gain Mind-use: a real-model slice whose eaten program is complex enough that Mind cannot find it directly (like the reuse package's quadratic word) — needs a real model exact on a harder closed task. None was found in three probe rounds (next best: step2 0.8167, alpha 0.6767, doubling 0.51).
- A strict-cold result: extraction from weights alone with no forward pass — not attempted here; the probe-oracle route is grey-box by construction.

## 7. Wall time per direction

| direction | wall time |
|---|---|
| Download + load | 494.0 s + 9.4 s |
| Probes (3 rounds) | not separately timed; minutes each on CPU (greedy generation, a few hundred prompts per task) |
| Warm-eat | not separately timed; minutes (enumerator runs + fresh verification) |
| Cold-eat | capture + probe curve + cold2 (minutes, not separately timed); by10 diagnosis `r7_cold3_diag` (minutes); augmentation `r7_cold4` **496.4 s**; layer test `r7_cold5` **183.4 s** |
| Mind-use | driver build ~74 s; run ~5 min (files written 11:11, binary built 11:05) |

Host note: round-7 torch jobs ran concurrently with the tensor-path build's suite; two of its suite FAILs were OOM kills under that contention (both pass on isolated re-run). Heavy jobs should stay sequential on this host.

## 8. Files

- `r7_model.json` — model identity + per-file SHA-256; `r7_load.json`
- `r7_probe.json`, `r7_probe2.json`, `r7_probe3.json` (+ `r7_probe*_summary.json`) — probed tasks + accuracies
- `r7_warm.json`, `r7_warm2.json` — warm results + nulls
- `r7_hidden.npz` — 2,042 captured hidden states; `r7_cold_probes.json` — probe layer curve
- `r7_cold2.json`, `r7_oracle_nets.pt` — nextnum cold PASS, by10 cold FAIL (original)
- `r7_cold3_diag.json` — which by10 k fail and why (hundreds digit, lasts 500–630)
- `r7_cold4.json`, `r7_oracle_nets_aug.pt` — augmented-probe attempt (58/61)
- `r7_cold5.json` — L10/L20 attempt (59/61, 56/61)
- `r7_minduse.py`, `r7_minduse_out/` — Mind-use run (25 rows, all audit 34/34)
- `r7_cold.py`, `r7_cold2.py`, `r7_cold3_diag.py`, `r7_cold4.py`, `r7_cold5.py` — cold scripts
- `REPORT.md` — this file
