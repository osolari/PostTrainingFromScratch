# C002 · The audience experiment

The [original manuscript](../../history/README.md) supplies the scientific structure. The opening adapts the quadratic in Appendix E.8 and the sky example in E.3–E.4, with the loss and gradient from E.1–E.2. The comparison of teachers, controlled change of audience, three compressed statements, counts, gradient calculations and experiments are original textbook material. The [source index](../../docs/survey-index.csv) marks intended destinations. It does not claim all material has been incorporated.

## What the experiment establishes

[Step 1](../../book/saim/ch01/01_main-chapter-code/step_01_model.py) fits previous-word logits from the 18 transitions in three unlabelled lines with a pseudocount of 1/16 per target. Each of two audience rows starts at zero. The model knows the reader through one explicit label. The six predictions include the stop token. Decoding ties follow vocabulary insertion order.

[Step 6](../../book/saim/ch01/01_main-chapter-code/step_06_update.py) compares two initial copies after one step at rate one. The loss sums six token losses and averages over demonstrations in each batch. There is no sampled training data or random initialization. Transcript values round the underlying logarithms for display.

| Intervention | Child margin | Student margin | Difference |
| --- | ---: | ---: | ---: |
| Initial counts | 0.0000 | 0.0000 | 0.0000 |
| Child only | 3.8283 | 2.0194 | 1.8089 |
| Child and student | 0.9278 | −0.9278 | 1.8556 |
| Child only, restore child row | 2.0194 | 2.0194 | 0.0000 |
| Child only, restore shared rows | 1.9846 | 0.0000 | 1.9846 |
| Child only, half step | 1.9909 | 1.0473 | 0.9435 |

The student's row has zero gradient in the child-only run. Changes in shared parameters still favor the plain explanation for that reader. Giving both demonstrations changes the student's ranking. Halving the child contribution alone leaves that ranking unchanged. The unrelated ice sentence is familiar text excluded from post-training. This measures interference with a memorized sequence. It cannot establish topic transfer, scientific understanding or the ability to extract audience instructions from natural language.

## Evidence and checks

- [Reviewed output](../../book/saim/reference/ch01) covers six programs, with identical listing copies in the LaTeX project. The required path uses Python alone. One wall-clock observation was 0.27 seconds for all six processes with Python 3.12 on the local arm64 Mac, including interpreter startup and transcript checks.
- The [test suite](../../tests) checks all 288 entries against centered differences, unobserved transitions, boundaries, a repeated word, scoring, order invariance, weight restoration, label swaps and evidence provenance.
- [Optional PyTorch comparison](../../book/saim/ch01/check_with_torch.py) used CPU float64 in PyTorch 2.12.0. The maximum absolute error across the two gradient comparisons was 1.11e−16. The maximum absolute errors after updating were 1.11e−16 for one example and 5.55e−17 for two.
- [Interactive exercise](../../book/saim/ch01/sky.html) runs locally. The JavaScript comparison checks all four training choices and 41 rates against Python for both audiences, three sequence scores and greedy generation. Static layouts and simulated controls were checked. No live browser was available during this review.
- The 28-page PDF contains five diagrams, two tables, eight Python excerpts, six program transcripts and 15 exercise pairs. All internal destinations resolve. The TeX build and separate local extraction of the Overleaf ZIP passed the warning checks. The reader ZIP was tested from a clean extraction. No material was published externally.

See the [active book status](../../BOOK_STATUS.md) for scope and [migration decisions](../../docs/IMPORT.md) for outstanding checks on the survey's original plots.
