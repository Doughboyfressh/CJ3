# Testing the causal role of a recovered Pi word

This follow-up uses the independent modular-arithmetic donor from the earlier cold-eating experiment. CJ3's Round 5 checkpoint and probe are a separate experiment. This package contains one shared upstream checkpoint and eight downstream checkpoints. Seed 2 uses the originally saved pair. Seeds 3 through 9 were reproduced with the original training script and the same hidden-symbol permutation, then saved. The regenerated downstream weights are included for portability.

## Reproduce

From this directory with Python 3.12, NumPy and SciPy, run the following in separate processes. The first command reads only parameter arrays to propose the rule and alignment. It freezes the prediction for every forced hidden label and last operand. The second command loads that commitment and evaluates the donor, controls and nulls.

    OPENBLAS_NUM_THREADS=1 python interventions.py freeze
    OPENBLAS_NUM_THREADS=1 python interventions.py audit

The audit requires seeds 2 through 9. Before scoring each donor, it reconstructs the commitment from the parameter arrays alone. A change to the fingerprint, words, label order or predicted tables stops the audit. The separate donor evaluation still measures the original frozen predictions.

On Windows set OPENBLAS_NUM_THREADS to 1 before invoking Python. The bundled run used NumPy 2.3.5 and SciPy 1.17.0. The frozen file SHA-256 is de121ef2514ff4c1994b39d465e245764b9447845c55814445a0d2e14ff60f12. Each seed entry also fingerprints its checkpoint bytes.

The recovered word is y=(6h²+9h+2c+7) mod 11, expressed in the recovered coordinate. To run it directly in a Linux CJ3 checkout, copy force-hidden.pi to examples/native, run ./build.sh examples/native/force-hidden.pi out/force-hidden, and run ./out/force-hidden 2 0. It returns 5. The native executable at CJ3 revision 282f5e8fd9251b6f10795746dc0360cb02c5e8b3 matched all 121 frozen outputs.

## Endpoints and changes

Each donor has 11 possible forced states and 11 possible final operands. We checked all 121 combinations for each donor, and all ten nonidentity replacements in every original three-input context. Once the hidden state is replaced, the first two inputs are no longer read by the second stage. Consequently many transitions share endpoints. The 106,480 transition count is coverage of a finite domain, not an independent sample size.

| Metric | Observed |
| --- | --- |
| Distinct forced endpoints agreeing with donor | 962 / 968 |
| Distinct forced endpoints agreeing with task law | 968 / 968 |
| Donors with exact predictions at every endpoint | 6 / 8 |
| Nonidentity replacements with correct final answer | 105,820 / 106,480 |
| Correct modular change from original donor answer | 105,248 / 106,480 |
| Correct final answer when original context was an error | 594 / 660 |
| Correct modular change when original context was an error | 22 / 660 |
| Correct final answer with injection shifted by one hidden label | 9,680 / 106,480 |

The modular change prediction uses the difference between the two frozen formula outputs. It receives no donor answer as an anchor. In the seed-4 donor, forcing h from 0 to 2 with c fixed at 0 changed the answer from 7 to 3. The recovered word predicted 7 to 5. The intended arithmetic gives 5. The four possible comparisons are explicit in the code: fidelity at the destination, fidelity of the change, task correctness, and miswired injection.

## Decoy paths

Two synthetic paths carry duplicate copies of the same natural hidden label, written through different dense orthogonal codebooks. A controlled downstream readout uses the first path, second path or the mean of both. These three variants reproduce the original donor's predictions on every ordinary input. The weight analyzer receives the two candidate write matrices and the read matrix. It nominates every path whose writes can change the projected feature vector. Numerical nomination alone need not imply an output change. The audit separately patches each path to every other state and checks actual class changes. In all 24 donor/wiring combinations the nominated set matches the observed set, including joint use in all eight shared-readout cases. The middle and codebook boundaries were supplied. The decoys and readouts were constructed, not learned.

## Nulls

Using the full proposer, there were 0 proposals in 64 independent random-weight replacements, 0 in 64 one-sided upstream shuffles, and 18 in 64 output-row shuffles. No candidate survived the exact donor comparison on the entire input domain. A proposal is eligible for the complete fidelity check even when its coefficients collapse to a simpler formula. The tests record individual outcomes. A different shuffle could legitimately correspond to a different simple rule.

A hard categorical bottleneck is explicit in this donor. Every ordinary hidden label is reachable. The forced endpoint can therefore also be reached by some ordinary input. The separate duplicate-path control adds off-diagonal states that ordinary inputs cannot reach. Neither experiment establishes causal abstraction inside an unmodified end-to-end transformer. Applying this method to Round 5 requires its own frozen checkpoint, recovered program, and a defined way to intervene at the proposed site while holding other paths fixed.
