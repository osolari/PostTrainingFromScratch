# C013 · Building a complete post-training pipeline

[Reading source](../../book/saim/latex_book_skeleton/chapters/ch11/chapter.tex) · [Offline experiment](../../book/saim/ch11/pipeline.html) · [Paper audit](SOURCES.md) · [Six programs](../../book/saim/ch11/01_main-chapter-code/) · [Records](../../book/saim/reference/ch11/)

## What survives one unaided draw?

The [opening batch](../../book/saim/reference/ch11/step_02_filter.txt) contains eight copies of the demonstration after selection. One step raises strict word success from 56.16% to 70.35% and repetitions from 1.77% to 2.22%. The student can adjust the opening probabilities but inherits the probability of repeating “Air” conditional on that opening. The chapter locates the error in that second conditional distribution.

The new material comprises six sections on printed pages 301–331 including the opener, 31 figures, two tables, 15 exercises on 332–334 and [worked answers](../../book/saim/latex_book_skeleton/chapters/ch11/solutions.tex) on 365–367. The external comparisons are readings of the source papers. The [production audit](../../book/saim/ch11/01_main-chapter-code/step_05_recipes.py) tests transcribed stage roles. No production model was trained here.

## Starting objects

* Rebuild the Chapter 2 SFT menu and Chapter 10’s revised parent from the [Chapter 9 pools](../../book/saim/reference/ch09/pools.csv) and [two responses](../../book/saim/reference/ch10/judges.json). Reuse one recorded deletion on 35 of 2,048 drafts. Use the 627 differing pairs to weight six smoothed comparisons. No additional judge calls. Check the parent, fitted score tilt and direct preference optimum against [rounds.csv](../../book/saim/reference/ch10/rounds.csv) within 1e−12 for each mass. The [lineage transcript](../../book/saim/reference/ch11/step_01_lineage.txt) gives input digest prefixes. The full digests and parameters are in the [checkpoint](../../book/saim/reference/ch11/checkpoint.json).
* Reserve the first two positions of SFT lists in trials 0–63 of 16 seeds for the earlier fit. Audit selection on positions 3–6 of those lists. This gives 992 demonstrations, 28 technical answers and four echoes among 1,024 winners. Keep trials 64–127 and the separate fresh column out of training. New studies generate fresh draws on the same support.
* Use Chapter 8’s unmodified word verdict. Only the demonstration passes on this menu. All evaluations sum the law for a single draw without search or selection. The original SFT model assigns only 4.96% to the menu before conditioning. The training study covers neither the full vocabulary nor new prompts.
* Check the [distillation calculations](../../book/saim/reference/ch11/step_03_distill.txt) separately from training runs. For forward KL the best constrained fit matches teacher opening mass exactly, leaving 0.0052241 nats of conditional error. Reverse KL weights the conditional error by the student's opening probability. A free second split recovers the teacher. Top-one fits use the closed simplex. The actual four-step students have finite logits throughout.

## One parent, four updates

The [individual draws and updates](../../book/saim/reference/ch11/students.csv) record 16 seeds × four branches × four rounds. Train three first-word logits at rate one, with two independent differences. Freeze the probability of repeating “Air” at 0.030528 to six places. Use the same seed and round keys across sampling branches. Mean end-of-run scores and cumulative per-run costs below come from the [sixth transcript](../../book/saim/reference/ch11/step_06_train.txt).

| Training input | Strict pass | Echo | KL from teacher, nats | Generated tokens | AI score lookups | Text targets in tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct RL with a leave-one-out baseline | 79.61% | 2.51% | 0.019115 | 770.31 | 128 | 0 |
| Best of four under the AI score | 84.37% | 2.66% | 0.020870 | 770.31 | 128 | 192.06 |
| Teacher samples | 77.31% | 2.43% | 0.033157 | 769.31 | 0 | 769.31 |
| Exact teacher vector | 77.29% | 2.43% | 0.031457 | 0 | 0 | 0 |

One sampled round costs 32 proposals. Count each stop. The soft branch reads one cached distribution four times. The zeros omit the common work of building the teacher and the cost of all updates. There is no timing or hardware comparison. Word pass favors filtering at this budget. Direct RL has the smallest average forward KL in this run. The paired pass difference is 4.76 percentage points with a standard error of 0.24. Variation is over streams on one fixed task. The three sampled branches do not share a common objective.

## Reset compared with continuation

A [separate study](../../book/saim/reference/ch11/mixed.csv) computes exact verifier control on the four leaves, scores 32 proposals per seed with the AI reward, and takes one of each adjacent pair. The same 16 replies supervise two students with a prior weight of four. The baseline restores the revised parent. The alternative keeps the generator. A hybrid takes the warm root and the original split. Each branch then optimizes the equal-weight score mixture by exact constrained control with its own reference. Seed zero decomposes the gain before refinement into 4.006 and 1.731 percentage points. Across 16 pools the refined pass rates are 92.79% and 96.02%. The selected histogram is a dataset. Infinite KL from the positive teacher records missing support in that dataset.

## Reproduction and review

Run `make sources`, `make check` and `make verify` at the root. The [companion guide](../../book/saim/README_COMPANION_CODE.md#resume-the-pipeline) shows the exact interruption commands. Use the same interpreter for both parts of a resume. The archived checkpoint stops after two rounds. Both CSVs cover the completed study. The mixed experiment is regenerated at export.

* [Mathematics](../../tests/test_pipeline_math.py) checks all four-draw rankings, all event permutations, both KL directions, gradients and support errors. [Integration](../../tests/test_pipeline_integration.py) reconstructs the updates, costs, paired errors and branch roles and rejects corrupted or incomplete histories. Uninterrupted and resumed exports agree byte for byte.
* [PyTorch](../../book/saim/ch11/check_with_torch.py) checks both optima at three penalty values, the expected leave-one-out gradient and all 256 updates in CPU double precision. Maximum update error was 2.22e−16. The main lab needs only the standard library.
* [Offline controls](../../tests/test_pipeline_lab.js) replay 128 temperature, coverage and capacity settings and 16 search budgets in Node using a simulated document. The fifth proposal first takes search above the one-draw ceiling. The controls check is separate from the print layout review.
* The first eleven chapters have 66 checked transcripts and 224 Python tests. Publication checks compile the reading edition and a freshly extracted Overleaf archive and run all chapters from the standalone reader archive. Original survey, template and earlier chapter records remain separate from the new results.
