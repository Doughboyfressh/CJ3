# Warm probe-to-program: first falsifiable experiment (route A)

Standalone prototype in `~/workspace/pi-eat-weights-prototype/`. CJ3 untouched,
no Pi life/suite/frontier run, no push/merge/deploy. All commands run with
`env -u PYTHONNOUSERSITE python3` (torch 2.15.0+cpu).

## Question

Can Pi eat a tiny donor model — run it on probe inputs, induce a program that
reproduces its behaviour, and verify the program exactly? This is route A from
the December 2026 deep-research report
(`~/workspace/research_notes/eating-llm-weights-20261207-0233/report.md` §6):
the only route where the target artefact is a program, verification is Pi's
native exact check, and no gradient, teacher, or pretrained base is needed.
The donor is an *oracle*, not a teacher.

## Setup

- **Domain:** modular addition mod 113 (the grokking domain; Nanda et al.).
  All 113 × 113 = **12,769** (a, b) pairs probed exhaustively.
- **Donor:** 1-layer transformer, d_model 128, 4 heads, sequence `[a, b, '=']`,
  predicts `(a+b) % 113` at the `=` position. ~250k params, ~1 MB on disk.
  Trained on a random 30% of pairs (3,830), tested on the other 70% (8,939).
  AdamW, lr 1e-3, weight decay 1.0, minibatch 512.
  Grokking trajectory (donor_grok.log): train 100% by step 1,000 while test
  sat at chance (~0.7%); test then climbed 1.0% → 4.4% → 10.7% → 34.0% →
  99.2% → **100% at step 5,500** (wall 435 s). One transient instability at
  step 3,000 (loss 1.36, train 82%) that recovered on its own.
- **Induction (Python stand-in for Pi's search, `eat.py`):** enumerate
  arithmetic expressions by AST node count (sizes 1, 3, 5, 7) over leaves
  `{a, b, 0, 1, 2, 3, 4, 5, 113}` and ops `{+, -, *, %}` (`%` by zero is
  defined as 0). Candidates deduplicated by their output signature on a
  200-probe set; survivors must match 100% on a 2,000-probe induction-train
  split. The constant 113 is the domain's modulus (inputs range 0..112) —
  it is task structure, not the answer.
- **Acceptance (not relaxed anywhere):** the winning program must match the
  donor on **100% of held-out probes** (10,769 pairs never used in induction)
  **and** be shorter than a lookup table of the pairs.
- **Null controls (mandatory):** same pipeline on (i) a randomly initialised
  donor, (ii) the grokked donor with weights shuffled within each tensor,
  (iii) a donor trained to memorisation only (no weight decay, stopped the
  moment train accuracy hit 100%).

## Results

| Arm | Donor vs truth (all 12,769 pairs) | Program found | Held-out program-vs-donor | Verdict |
|---|---|---|---|---|
| **Grokked donor** | **1.0000** | `((a + b) % 113)`, **5 nodes**, 2,672 candidates tried | **1.0000 (10,769/10,769)** | **PASS** |
| Random donor | 0.0089 (≈ chance 1/113) | none up to size 7 (74,998 tried) | — | PASS (correctly rejected) |
| Shuffled donor | 0.0087 (≈ chance) | none up to size 7 (74,998 tried) | — | PASS (correctly rejected) |
| Memorised donor (induction on all pairs) | 0.3030 (100% on its 30% train pairs, 0.44% elsewhere) | none up to size 7 (74,998 tried); best `((a + b) % 113)` at 27.5% | — | PASS (correctly rejected) |
| Memorised donor (induction only on its train pairs) | 0.3030 | `((a + b) % 113)`, 5 nodes, 2,709 tried | **0.0044 (39/8,939)** | PASS (correctly rejected) |

### The grokked donor: eaten

- Induced program `((a + b) % 113)`, 5 AST nodes, found after 2,672
  candidates (0.5 s of search; full pipeline 5.8 s).
- Held-out match **100% (10,769/10,769)** against the donor.
- Compression: **5 nodes vs a lookup table of 12,769 entries** (~38,307 nodes
  at 3 nodes per entry) — a ~7,600× compression. This is eating, not
  memorisation: the program is shorter than the data it reproduces.

### The nulls: what the high "best match" numbers mean

Two null arms show best-candidate train matches that look alarming at first
glance — 59.5% (random) and 90.5% (shuffled) — and they need explaining,
because they are the reason the 100% bar exists:

- The untrained and shuffled donors are **near-constant functions**. The
  random donor outputs only 3 distinct tokens over all 12,769 pairs: token 32
  on 62.4%, token 12 on 36.9%, token 112 on 0.7%. The shuffled donor is the
  same shape: token 90 on 89.5%, token 37 on 7.5%, token 64 on 3.0%.
- The search's best candidates are therefore **constant programs**: `(2*(4*4))`
  = 32 (59.5% match) and `(2*(3*(3*5)))` = 90 (90.5% match). They match the
  donor's modal output and nothing else.
- They can never reach 100% because the donor's output *does* vary. The 100%
  held-out requirement is exactly what rejects them. A looser bar (say 90%)
  would have falsely "eaten" the shuffled donor. The bar was not loosened.

### The memorised donor: rejected two ways

- **Induction on all pairs (route A as specified):** no program found. The
  donor's behaviour on the probe set is a mix of memorised-correct (30%) and
  garbage (70%); no short program reproduces the mix. Best candidate is the
  true program at 27.5% — it matches exactly the memorised fraction.
- **Induction only on the donor's training pairs:** the true program is found
  (it is correct wherever the donor was trained), but held-out
  program-vs-donor is **0.44% (39/8,939)** — the donor's own test accuracy.
  The program is right; the *donor* is wrong on held-out. The pipeline
  correctly rejects it. This is the control doing its job: it distinguishes
  "Pi learned the donor's behaviour" from "Pi learned the true function".

## Verdict

**Warm probe-to-program works on this domain, and the experiment passes its
own falsification tests.** A grokked donor's behaviour compresses 12,769 pairs
into a 5-node program verified exactly on 100% of held-out probes, while all
three nulls are correctly rejected — including the memorised donor, which is
rejected under both probe-split designs.

What this does and does not say about eating a real LLM:

- **It says:** behaviour is discrete and learnable; exact verification plus
  null controls work as a guard against fooling ourselves; a donor that has
  genuinely generalised can be eaten into a program far shorter than its
  behaviour table.
- **It does not say:** anything about factual knowledge — this domain is one
  algorithmic operation, no facts, no language. The donor was trained on this
  exact task; a real LLM's knowledge is distributed, entangled across many
  behaviours, and not one clean function. The search DSL contained the
  answer's ingredients (`+`, `%`, the modulus 113); this is recovering a known
  form from behaviour, not discovering unknown structure.
- **The sharpest limit:** this experiment eats the donor's *behaviour*, not
  its *weights*. The weights were never read. The cold problem — finding
  structure inside the weight file itself — is untouched by this result.
  Warm eating is behaviour cloning into a verified program. That is valuable
  and it is the only route with exact verification, but it is not "reading
  the file".
- **Next steps (from the research report):** repeat on copying / sorting /
  Dyck-1, then on a two-step composition (variable assignment + modular
  addition) to test library composition. The cold route that would actually
  read weights is approach B (MLP key–value extraction filtered by a
  random-matrix null) — a separate experiment, not attempted here.

## Reproduce

```
cd ~/workspace/pi-eat-weights-prototype
env -u PYTHONNOUSERSITE python3 train_donor.py --arch transformer --p 113 \
  --train-frac 0.30 --wd 1.0 --lr 0.001 --steps 15000 --batch 512 \
  --d 128 --heads 4 --eval-every 500 --out donor_grok.pt --log donor_grok.log
env -u PYTHONNOUSERSITE python3 train_donor.py --arch transformer --p 113 \
  --train-frac 0.30 --wd 0.0 --lr 0.001 --steps 8000 --batch 512 \
  --d 128 --heads 4 --eval-every 250 --stop-train-acc 0.999 \
  --out donor_memorised.pt --log donor_memorised.log
env -u PYTHONNOUSERSITE python3 make_nulls.py --donor donor_grok.pt
env -u PYTHONNOUSERSITE python3 eat.py --donor donor_grok.pt --tag grok
env -u PYTHONNOUSERSITE python3 eat.py --donor donor_random.pt --tag random
env -u PYTHONNOUSERSITE python3 eat.py --donor donor_shuffled.pt --tag shuffled
env -u PYTHONNOUSERSITE python3 eat.py --donor donor_memorised.pt --tag memorised
env -u PYTHONNOUSERSITE python3 eat.py --donor donor_memorised.pt \
  --tag memorised-ontrain --induce-on donor-train
env -u PYTHONNOUSERSITE python3 test_search.py   # numpy-only search unit test
```

## Files

- `train_donor.py` — donor training (transformer grokking setup; MLP fallback
  included, unused). Timing measured first: transformer 110 ms/step, MLP
  18 ms/step at batch 512; the transformer was used because it is the
  canonical grokking setup and it fit the budget.
- `eat.py` — exhaustive probing, DSL search, held-out verification, summaries.
- `make_nulls.py` — random + shuffled null donors (no training).
- `test_search.py` — numpy-only unit test: search finds `((a+b)%113)` from
  ground-truth probes, held-out 100% (10,769/10,769).
- `donor_grok.pt`, `donor_memorised.pt`, `donor_random.pt`,
  `donor_shuffled.pt` — donor checkpoints (~1 MB each).
- `donor_grok.log`, `donor_memorised.log` — training logs.
- `summary_{grok,random,shuffled,memorised,memorised-ontrain}.json` — numbers.

## Compute

- Donor grokking: 435 s wall (5,500 steps). Memorised donor: 81 s.
  Induction + verification across all five arms: ~41 s total. Search unit
  test: ~1 s. Total host compute ≈ 10 minutes, run while a separate
  compositional-tasks build owned the CJ3 tree; this prototype never touched
  it. Host: 1.5-CPU quota, 7.7 GiB RAM; torch threads capped at 2.

## Limitations (honest)

- The induction search is a Python stand-in, not Pi's own search; the DSL,
  the constant set, and the enumeration order are the prototype author's, not
  Pi's. Porting the search into Pi's DSL is separate work.
- One domain, one operation, one donor. No evidence about factual knowledge,
  multi-behaviour donors, or composition yet.
- The modulus 113 is supplied as a constant (it is the domain size, visible
  in the inputs). A version with no modulus constant would need the search to
  construct 113 from small ints (e.g. `113 = ...`), which the DSL can do at
  larger sizes — not tested here.
- The grokked donor was trained on the same task it was probed on. A donor
  that generalises to a *new* task family is a harder test, not attempted.
- No weights were read. Cold eating remains undemonstrated, here and in the
  literature.
