# C018 · Review of 180 exercises and worked solutions

Each chapter report below gives an independent answer or calculation for each of its 15 exercises, followed by the result of comparing it with the manuscript. The [exercise index](exercises.csv) lists the title, printed page, PDF page, link key and revision status for every question and solution.

The review began with the prompts, chapter definitions and available data. Solutions were derived separately before consulting the corresponding answer key. For numerical problems the checks used the original counts, exact finite distributions or saved checkpoints. For proofs they included support, boundary cases and equality conditions. For experimental designs they identified what changes, what stays fixed, what is measured and which observations can be treated as independent. Proposed experiments remain designs unless the text identifies a measured result.

The original numerical conclusions held up. Some answers omitted steps, left an assumption implicit or addressed only part of the prompt. The revised edition changes **50 question texts and 130 worked answers**. Both changed in 43 pairs, giving 137 pairs with at least one edit. The other 43 pairs were checked and retained. These counts include improvements to presentation. They compare individual entries against revision 50e2645, ignoring changes in spacing between words and surrounding section instructions.

## Where to find each set

The page ranges below use printed numbers. For a viewer that starts counting at the cover, add 26. The index gives both numbering systems.

| Chapter and review | Exercises | Answers | Questions edited | Answers edited |
| --- | --- | --- | ---: | ---: |
| [1 · Model, gradients and audience](ch01.md) | 18–20 | 21–23 | 5 | 9 |
| [2 · Supervised fine-tuning](ch02.md) | 47–49 | 50–52 | 5 | 12 |
| [3 · Reward modeling](ch03.md) | 79–81 | 82–84 | 5 | 8 |
| [4 · Reinforcement learning](ch04.md) | 109–111 | 112–114 | 4 | 12 |
| [5 · PPO](ch05.md) | 142–144 | 145–147 | 4 | 12 |
| [6 · DPO](ch06.md) | 178–180 | 181–183 | 4 | 11 |
| [7 · RLOO and GRPO](ch07.md) | 213–215 | 216–218 | 4 | 11 |
| [8 · Verifiable rewards](ch08.md) | 249–251 | 252–254 | 3 | 12 |
| [9 · Process supervision and search](ch09.md) | 287–289 | 290–292 | 6 | 11 |
| [10 · AI feedback and self-play](ch10.md) | 325–327 | 328–330 | 5 | 12 |
| [11 · The post-training pipeline](ch11.md) | 362–364 | 365–367 | 3 | 10 |
| [12 · Measuring improvement](ch12.md) | 403–405 | 406–408 | 2 | 10 |
| **Total** | **180** | **180** | **50** | **130** |

## Examples of the changes

- **2.1 and 2.6** now show which denominator changes when turns are joined and which expected gradient a random record estimates. Keeping these two issues separate prevents an incorrect switch from the mean of sums to a sum over the whole batch.
- **3.12** now characterizes both optimal budgets when an extra draw has exactly zero gain. A bound on the geometric tail justifies the leading constant in the miss probability.
- **4.10** gives squared errors of 0.01494, 0.01529 and 0.02030 for trace parameters 0, 1/2 and 1 with 16 draws. This explains why the larger bias at zero can accompany the lowest total risk.
- **5.12** derives the constrained policy by separating the binary divergence on ice from the conditional divergence on the other replies. The constraint costs about 0.12106 in the regularized objective.
- **6.15** splits the DPO versus PPO hit difference into three terms. Changing the assumed reward on the unobserved echo is one term. The other two compare fitted policies with specified exact optima.
- **7.11** shows how an update on two replies can change the mass of a third reply that never appeared. **8.6** proves why seeing an echo is insufficient for two normalized reward vectors to differ.
- **9.6** distinguishes drawing distinct saved indices from sampling the empirical distribution with replacement. The solution proves the direction of the bias.
- **10.13, 11.15 and 12.14** separate revision quality from learning, test whether a later stage erases an earlier gain, and specify the evidence required for a one-point accuracy margin. A wide interval leaves the last question unresolved.

## Reproducing the checks

The 30 new numerical tests use the Python standard library and saved data. They cover selected computations that are especially sensitive to normalization, signs, independent sampling and finite precision. The reports also cover proofs and experimental designs that cannot be certified by numerical tests alone.

| Tests | Independent calculations |
| --- | --- |
| [Chapters 1–3](../../tests/test_exercises_123.py) | Reconstruct the smoothed model, differentiate complete losses, enumerate splits and rankings, refit a perturbed reward and sum all 1,024 ordered pools of five replies. |
| [Chapters 4–6](../../tests/test_exercises_456.py) | Enumerate 969 histograms of 16 draws, compare matched KL budgets, check clipped gradients, impose the ice constraint and perturb unseen-reply probabilities. |
| [Chapters 7–9](../../tests/test_exercises_789.py) | Check copied draws, stale returns, all 65,536 ordered groups of eight, selection bias, paired uncertainty and underflow in trace scores. |
| [Chapters 10–12](../../tests/test_exercises_101112.py) | Recompute judge aggregation, alternating self-play updates, distillation, divergence gradients, search budgets and confidence bounds. |

From the repository root, run the additional calculations alone with the following command.

~~~sh
python3 -m unittest discover -s tests -p 'test_exercises_*.py' -v
~~~

The full run passed all 279 tests and reproduced the 72 section transcripts. The extracted companion and the separately compiled Overleaf source also passed their checks. The full check uses the repository's normal build and the [PDF navigation audit](../C017/check_pages.py). The [page inventory](../C017/pages.csv) remains valid. Its columns describe the locations of numbered material and internal links.

~~~sh
make verify
python3 reports/C017/check_pages.py > build/pages.csv
diff -u reports/C017/pages.csv build/pages.csv
~~~

The navigation audit requires PyMuPDF. The 437-page edition retains five problems or five worked answers on each of the 72 exercise and solution pages. Each exercise links to its solution three pages later, and each solution links back. All 360 destinations in these pairs, the 24 contents links for the two sections in each chapter and the full set of 1,099 internal links were checked. The chapter programs, recorded results, diagrams and SAIM style are unchanged.
