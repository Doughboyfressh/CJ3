# Reusing a word recovered from weights in Pi's Mind

This package tests whether Mind can use a word recovered from a trained modular-arithmetic donor to solve new tasks. The original study used CJ3 commit 282f5e8fd9251b6f10795746dc0360cb02c5e8b3. The runnable driver imports the current Mind implementation directly and keeps its vocabulary isolated.

## What was supplied

The earlier weights-only experiment produced a pair of arithmetic steps. The frozen coefficients and the SHA-256 of the original intervention commitment are in frozen-words.json. The runner translates those two steps into a single L-to-I Mind word using existing operations, with a three-item list as the calling convention. The word returns an undefined result outside the original domain of three residues in 0 through 10. The runner checks the serialized word against the independently written training law on all 1,331 valid triples before the paired search. The donor and its weights are absent at runtime.

Heed receives the same two numeric examples of the word “brim” used by the repository's native reuse example. It resolves them to adding one to each list element. Both words are saved in Mind's standard vocabulary format and each subsequent search is run in a new process. The measured library-true.txt contains the two words. The import-true.txt file contains just the one recovered word, with its input guards. Either is a standalone vocabulary file for code using Mind's load_lib.

## Paired experiment

The driver validates the donor in its own vocabulary before adding it to the pair. It rejects incomplete expressions and missing word references. The paired search and a search from a Mind checkpoint use the same checks for separate practice and validation inputs. Both run each proposed solution through the native evaluator and the interpreter. The paired search fixes the two activation flags for each control. Checkpoint recall can temporarily offer dormant words and report the ones that helped, leaving the checkpoint unchanged.

The four transfer tasks deliberately use the donor skill. They require reversing the list before applying it, sorting before applying it, incrementing each item before applying it, or adding the sum of the unmodified list to its result. Input triples contain digits 0 through 9, so incremented triples are still legal donor inputs. A fifth, unrelated task asks for the difference between the largest and smallest value.

Only input-output examples enter the solver. The search reads 16 practice pairs and uses 12 additional pairs for candidate verification. The final audit uses the other 972 triples in the entire 1,000-input domain, none of which are provided to the solver. These are different compositions and withheld inputs. The donor's own small arithmetic domain was previously exhaustively checked.

Five conditions share the same examples, primitive functions, and search limits. The two active flags control availability of the library words. A matched decoy changes one coefficient in the imported rule, keeping its type, expression shape and domain guard. The primary limits are those in CJ3's examples/native/reuse.pi: maxsize 4 and forward cap 20,000. Mind also has a meet-in-the-middle stage, so its reported total effort can exceed the forward cap. Effort is Mind's search counter, not wall-clock time.

| Available vocabulary beyond the primitives | Transfer tasks solved | Unrelated range task |
| --- | ---: | ---: |
| Neither word | 0/4 | 1/1 |
| Heed only | 0/4 | 1/1 |
| Imported word only | 3/4 | 1/1 |
| Heed and imported word | 4/4 | 1/1 |
| Heed and incorrect import | 0/4 | 1/1 |

Every returned transfer solution passed all 972 audit cases for its task. For incrementing before applying the donor skill, Mind found w1(w0(x)) at reported effort 203. No composition order or solution tree was supplied. In an additional size-6 run at the same 20,000 forward cap, Heed alone and the import alone still missed; the pair again succeeded. This measures a bounded-search gain. A different search, more resources or a different task family can yield different results.

The runner also exercises all public list practice tasks in list_tasks() under the same primary limits, using the repository's examples and verification cases, once with Heed and once with Heed plus the import. Both configurations solved the same 9 of 23 tasks with identical returned programs and summed search effort (9,721). This comparison uses no external locked-test data. Exact returned trees, counter values, the known-domain checks, and the additional size-6 experiment are in measured/.

## Reproduce

The Python runner uses only the standard library (Python 3.10+). Build the native driver in a CJ3 checkout, using its normal source lookup, then invoke the runner with the binary path and a fresh output directory outside `.pi-profile` and `.pi-checkpoints`. Each driver call starts in an empty temporary directory without the caller's session token. The driver itself uses no Python.

Before writing any results, the runner checks the digest of the [frozen intervention proposals](../pi-cold-interventions/frozen-interventions.json) and compares both words against all eight donors. For a standalone copy, pass `--commitment PATH` to point to that JSON file. The reuse test needs no model checkpoints.

Linux x64, from the CJ3 checkout:

    cp /path/to/package/mind-reuse.pi examples/native/
    ./build.sh examples/native/mind-reuse.pi out/mind-reuse
    python3 /path/to/package/run.py out/mind-reuse /tmp/pi-reuse-results

The native comparison was run on Linux. For a Windows x64 checkout, place mind-reuse.pi in examples\native, build it with build.cmd examples\native\mind-reuse.pi out\mind-reuse.exe, then provide that binary to run.py. The results directory must be new. Generated vocabulary files are local experiment inputs. No profile edit is needed.
