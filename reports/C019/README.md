# C019 · Mathematical review of Post-Training from Scratch

The review covers the introduction and every section of the twelve chapters. Each report below derives the results from the stated model, probability law or recorded data, then checks the corresponding formulas and numerical claims. The [result index](results.csv) gives manuscript locations and the [page inventory](pages.csv) maps printed pages to PDF pages. The [exercise review](../C018/README.md) contains a separate solution to each of the 180 problems.

## What changed in the book

| Review | Main calculation and correction |
| --- | --- |
| [Introduction](intro.md) | Separate prompt and completion variance. Derive the sign of the plug-in bias for repeated attempts and check KL optimality at zero probability. |
| [1 · Conditional language models](ch01.md) | Prove the converse for representable conditional tables. Derive the Hessian null space and show how shared and reader gradients give each score slope. |
| [2 · Supervised fine-tuning](ch02.md) | Identify the gradient that can reach a masked hidden state. Derive both adapter gradients, the sign symmetry and the effect of reusing an updated factor. |
| [3 · Reward modeling](ch03.md) | Prove the directed connectivity criterion for a finite optimum with free scores. Derive the discrete selection law, its KL bound and the two different optimal sampling budgets. |
| [4 · Reinforcement learning](ch04.md) | Construct a bigram for every attainable positive menu law. Treat zero reference mass, countable support and a best value that finite logits can approach but cannot attain. |
| [5 · PPO](ch05.md) | State which values, targets and distributions are frozen. Account for truncation, clipped signs, first-order agreement and two distinct sampling streams. |
| [6 · DPO](ch06.md) | Include isolated replies in the comparison graph and retain the finite-step residual in the hit comparison. Distinguish the 64 updates in Figure 6.19 from the 256-update endpoint. |
| [7 · RLOO and GRPO](ch07.md) | Factor the covariance terms and distinguish fresh groups from reused data. Across 16 paired runs the standard error is 0.35501339 percentage points, rounding to **0.36**. |
| [8 · Verifiable rewards](ch08.md) | Give the total variation argument, the strict condition for the tie-probability inequality and the hypotheses for conditional contrast. |
| [9 · Process supervision and search](ch09.md) | Derive the smoothed prediction and telescoping likelihood. Check the unique-mode assumption, the query budget and the sign change after five draws. |
| [10 · AI feedback and self-play](ch10.md) | Derive label-order effects, the judge fit and the stability conditions for repeated updates. Separate averaging probabilities from pooling output mass. |
| [11 · The pipeline](ch11.md) | Solve the constrained likelihood and reverse KL projections. Separate population acceptance from a finite training sample and treat boundary probabilities. |
| [12 · Evaluation](ch12.md) | Derive the uncertainty, selection and budget bounds. The imitation policies give 25 different first replies across 1,024 paired trials. Only 20 change the verdict, ten in each direction. |

## How to interpret the results

**Conditioning.** The [four-step supervised policy](../../book/saim/reference/ch02/sft_parent.json) gives the complete child demonstration mass $0.0265093$. The same weights give $0.534866$ after conditioning on the four replies and $0.968654$ after conditioning again on their common Air opening. All three numbers describe different events. Chapter 12 holds the child's four strings fixed when the reader changes.

**Objective and coordinates.** The reference $q$, collecting policy $b$ and current policy $p$ have separate roles. The menu reference changes to the revised parent $s$ in Chapter 11. In the KL objective $\beta$ is the price of a nat. A scale inside a pair logit also depends on the assumed preference temperature. A stationary distribution on the full simplex need not be attainable in a bigram, and two parameterizations with identical observed odds can have different unobserved probabilities.

**Where finite training matters.** In Chapter 6 let $t$ be the echo probability and $c_{p,M}$ the matched share conditional on a non-echo. Denote the corresponding optimum values by $t^*,c^*_M$. Direct subtraction yields

$$
p_M-u_M=(t^*-t)c_M^*+(1-t)(c_{p,M}-c_M^*).
$$

Only the first term remains when the conditional shares agree. The second term matters at initialization and is small at the reported tree endpoint. Treating it as identically zero would confuse an optimization trajectory with the family of exact solutions.

**Evidence.** The calculations use the book's constructed preferences, saved checkpoints, candidate lists and run records. Pairing uses the training run as the independent unit for comparisons across runs. Exact menu probabilities eliminate sampling noise conditional on a trained policy. Variation across trained policies remains. The calculations do not reproduce external training studies or establish transfer beyond the tiny example. The underlying checkpoints, datasets, transcripts and lab programs are unchanged.

## Coverage and reproduction

The [index builder](index_results.py) matches each of 86 labeled equations, 13 propositions and three theorems to its compiled number, printed page and the corresponding section of the review. Four of the equations are in the introduction. It also locates 237 unnumbered display blocks in the main prose and includes a row for each section without a display. A display is a typesetting unit. Inline reasoning, tables and figure interpretations are discussed in the chapter reports. Unnumbered blocks use source lines because they lack page anchors.

The 50 additional numerical tests are grouped by the part of the book they check.

| Tests | Independent checks |
| --- | --- |
| [Introduction and 1–3](../../tests/test_math_123.py) | Binomial enumeration, exact ranks, directional curvature, all 288 checkpoint entries, adapter dynamics, reward Hessian, backward recursion over unrestricted generation and filtering |
| [4–6](../../tests/test_math_456.py) | Tree gradients and values, KL infima, critic bias, 1,632 PPO records and 771 DPO trajectory points |
| [7–9](../../tests/test_math_789.py) | Ordered groups and lists, estimator means and covariance, verifier contrasts, stopped probabilities and seed differences |
| [10–12](../../tests/test_math_101112.py) | Reconstructed fits and feedback dynamics, four training paths, paired outcomes and all 2,560 evaluation cells |

Run from the repository root with the book's build dependencies installed. The final command additionally uses PyMuPDF.

~~~sh
make sources
python3 -m unittest discover -s tests -p 'test_math_*.py' -v
make verify
make check-labs
python3 reports/C019/index_results.py
python3 reports/C017/check_pages.py > build/pages-current.csv
diff reports/C019/pages.csv build/pages-current.csv
~~~

All 329 tests passed. The twelve chapter runs reproduced the archived transcripts. The reader archive replayed successfully and the Overleaf archive compiled in a clean directory. The offline lab checks passed. The regular book build retains 437 PDF pages. Visual checks covered the changed pages, and the page audit checked all 1,098 internal links, including both directions of every exercise and solution pair. The 24 contents links for these sections also resolve correctly.
