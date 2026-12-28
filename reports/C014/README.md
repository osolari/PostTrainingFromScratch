# C014 · What actually improves a language model?

[Reading source](../../book/saim/latex_book_skeleton/chapters/ch12/chapter.tex) · [Paper checks](SOURCES.md) · [Offline lab](../../book/saim/ch12/evidence.html) · [Six programs](../../book/saim/ch12/01_main-chapter-code/) · [Records](../../book/saim/reference/ch12/)

This is the last of twelve planned chapters. The text and its 35 figures run from printed page 335 through 369. The [15 exercises](../../book/saim/latex_book_skeleton/chapters/ch12/exercises.tex) follow on 370–372 and the [worked answers](../../book/saim/latex_book_skeleton/chapters/ch12/solutions.tex) on 406–408. Two tables describe the evaluation criteria and the final decision. The paper notes distinguish the supplied survey’s arithmetic, independent research results, constructed counterexamples and measurements on the sky model.

## What the evaluator can see

The [protocol](../../book/saim/reference/ch12/suite.json) gives the menu order, four core requests, four probes, matched draws, scorers, rate and routing choices. These are retrospective diagnostics. Chapter 11’s outcomes were known before this audit. Fresh evaluation streams give new draws from existing policies. No new judges were called.

Chapter 12 keeps the child’s four strings fixed for both audiences. M is the plain explanation, O is the technical explanation even with the physics tag, I is the familiar ice sentence and D repeats Air. All contain the stop. The strict card checker, loose and form checks, count head and AI reward are inherited unchanged. Only M passes the strict check on this menu. The inventory note is generated independently and cannot certify a hidden reasoning process.

## Rebuild and compare

[Step 2](../../book/saim/ch12/01_main-chapter-code/step_02_paired.py) verifies the saved round-two checkpoint, regenerates the training prefix and continues training. It checks the original draws, retained targets, positions, bills and rounded measurements for all 256 [training rows](../../book/saim/reference/ch11/students.csv). Four methods used the same revised parent and four root updates. Direct RL and filtering each generated and scored 128 candidates per seed. Hard imitation sampled a teacher. Soft imitation read an exact cached vector.

The [new lists](../../book/saim/reference/ch12/outcomes.csv) cover five policies × 16 seeds × 64 trials × four draws. Within each seed and trial, the inverse CDF uses the same uniforms, independent of training. Positions are one-based. Seeds and trials are zero-based. Ties return the earliest maximum. The probability columns below are computed separately per seed before averaging.

| Policy | Exact first pass | At least one in four | Count winner in four | First hits / 1,024 | Count hits / 1,024 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Revised parent | 56.16% | 96.31% | 89.98% | 567 | 931 |
| Direct RL | 79.61% | 99.83% | 90.24% | 811 | 929 |
| Filter | 84.37% | 99.94% | 89.76% | 853 | 927 |
| Hard | 77.31% | 99.72% | 90.43% | 787 | 934 |
| Soft | 77.29% | 99.73% | 90.45% | 787 | 933 |

The paired filter minus RL first-draw difference is +4.76 points with standard error 0.24. Under count selection the exact difference is −0.48 points with standard error 0.023. In the filtered lists, 1,023 contain M and 927 return it. The pressure curve starts again from the revised parent. [Its rows](../../book/saim/reference/ch12/pressure.csv) compare selection with exact free-leaf KL control. They share a reward and a starting law. Their horizontal coordinates do not represent a common compute budget. The independent word check does not measure human preference.

The [paired test](../../book/saim/reference/ch12/step_02_paired.txt) holds the request and judge fixed. The 16 streams estimate variation across training runs. Sampled differences also include test draws. Both imitation methods have 787 sampled passes. Their [first replies differ on 25 trials](../C019/ch12.md), changing the pass verdict on 20 of them. Their exact difference is 0.018 points with standard error 0.556 points. The illustrative interval assumes independent seed differences, with an approximate normal model. It cannot establish equivalence.

## What the budget counts

[Step 4](../../book/saim/reference/ch12/step_04_costs.txt) uses the actual lengths, scores and supervised targets from the saved runs. Match the average filtered pass probability by using three attempts with probability 0.33268 and two otherwise. The AI score ranks M first. The early rule can certify M and stops at the first success. Charge one illustrative unit per generated token, supervised token and lookup. Training first becomes strictly cheaper at 106 requests against batches or 242 against sequential early stopping. Both services have the same expected word pass rate. The two AI calls and all common generation and fitting work are already available. Device speed, memory occupancy and latency are outside this measurement.

## How the second reader changes the conclusion

[Step 5](../../book/saim/ch12/01_main-chapter-code/step_05_transfer.py) restores the revised 288-parameter model. Both extensions add the same log ratios at the initial position for the child. Sharing this offset across tags leaves the Chapter 1 difference of margins invariant. Gating applies it to the child alone. Under the shared implementation the filtered policy reduces the technical target probability from 53.11% to 21.70%. Under the gate it stays at 53.11%. These are two possible extensions of a policy whose original task specifies no physics-student behavior.

[Step 6](../../book/saim/ch12/01_main-chapter-code/step_06_decide.py) scores the same two tags for sky and ice. Without a question channel the four-cell hit rate is bounded by one half. With the externally supplied topic flag it fits one additional first-word logit to the child ice target at rate four. The gated filter reaches 74.16% on the four equally weighted cases and 3.72% unrestricted exact-string probability. The parent with the same bit and fitting rule reaches 69.33% on the menu. The child ice case trained this last coefficient. The ice sentence was present in pretraining. The physics ice case tests reuse of the coefficient across tags. The visitor is an interpolation of tag logits, and the false-premise probe tests the input interface. Neither probe is evidence of language understanding.

The [2,560 audit rows](../../book/saim/reference/ch12/audit.csv) preserve all eight cases per seed, route, bit and arm. The [20 summaries](../../book/saim/reference/ch12/summary.csv) give the per-case means and the equally weighted hit, raw and Brier results for the four core cases. The lab can interpolate between the two routes and change the mix of sky requests independently. The four-case table keeps equal weights.

## Verification

Run `make sources`, `make check` and `make verify`. The [companion guide](../../book/saim/README_COMPANION_CODE.md) includes the command to export all five evaluation files. Replay the checkpoint with the recorded inputs and interpreter-compatible floating-point behavior.

- [Protocol tests](../../tests/test_evidence_protocol.py) independently reconstruct all trial lists, uncertainty calculations, rankings, KL curves and failure cases. [Transfer tests](../../tests/test_evidence_transfer.py) check the revised model, probabilities, costs, route effects, export identity and missing or duplicated keys. The repository has 242 Python tests.
- The [optional PyTorch check](../../book/saim/ch12/check_with_torch.py) enumerates 256 ordered groups per four-way selection, differentiates the winner laws, checks nine control solutions and reconstructs the revised weights and all 2,560 evaluation cells in double precision. Maximum absolute error over these checks was below 4e−15.
- The [Node checks](../../tests/test_evidence_lab.js) cover 1,920 search settings, 101 levels of sharing and the 20 summary rows. They use a simulated document. A live browser preview was unavailable.
- Publication checks cover the complete PDF, exercise links, independently extracted source and reader archives, and all 72 reader transcripts. The original inputs remain unchanged.
