# C008 · Direct preference optimization on four replies

[Chapter 6](../../book/saim/latex_book_skeleton/chapters/ch06/chapter.tex) spans printed pages 133–165, beginning on PDF page 151. The [15 worked solutions](../../book/saim/latex_book_skeleton/chapters/ch06/solutions.tex) span pages 181–183. The 25 [editable figures](../../book/saim/latex_book_skeleton/shared/figures/ch06) include analytical diagrams, measured training paths and a decomposition of the difference from PPO. Table 6.1 records training costs. Table 6.2 separates two experiments in the DPO paper.

## Starting point

We read the [six Chapter 3 rows](../../book/saim/ch03/01_main-chapter-code/step_01_votes.py) and condition on a decisive vote. In each reader’s role order the wins and losses are 3 to 1 on M/O, 6 to 1 on M/I and 2 to 1 on O/I. This keeps both directions of 28 constructed decisions and excludes two ties. The four separate preferences for M over the repeated opening D stay outside the fit. The demonstration M and the other sky answer O exchange texts between readers. I is the familiar ice sentence.

The four stopped replies carry probability 0.04956256 per tag under the balanced four-step SFT checkpoint. We reconstruct their log probabilities from the target masks, include the stop and normalize over those four replies. Every fitted policy starts at this conditional distribution q. DPO uses the votes and q. The previously fitted reward enters the inversion check and evaluation only. The count-feature control borrows the feature map and starts its two coefficients at zero.

| Evidence under `book/saim/reference/` | SHA-256 |
| --- | --- |
| [ch02/sft_parent.json](../../book/saim/reference/ch02/sft_parent.json) | `58666b29e4cf84d66aaff0c85e0ab8bd8224512c94042f20800793eb0e6b65f3` |
| [ch03/reward.json](../../book/saim/reference/ch03/reward.json) | `c5fd3f50e4d89e7f732c245d2806d550de565586044b21f4a44d0ce22314271b` |
| [ch04/control.json](../../book/saim/reference/ch04/control.json) | `79f3821dc0cb84a021fba42402acba6cd5e549b4494b2a387878c343945d40de` |
| [ch05/ppo.json](../../book/saim/reference/ch05/ppo.json) | `a9ffc7cffa67d49dbbfcd45afaf42b74f02ba2c2956b53f6f74fe2dd01a04778` |
| [ch05/study.csv](../../book/saim/reference/ch05/study.csv) | `6cef9d94c90a4c0318ba764880f9cb4845d1586865738cd184418f333fcdb254` |
| [ch06/dpo.json](../../book/saim/reference/ch06/dpo.json) | `04ad5fea6c70066139bea262caf9d8ad18e3e8c561a9e427afe393553a96bf6e` |
| [ch06/trace.csv](../../book/saim/reference/ch06/trace.csv) | `6ef39aa15403ed22ac3c64e7a552faaa0b4c11a99e4e519a7f1fac5e5b932657` |

## What does the experiment establish?

For a fixed prompt, positive reference, finite rewards and positive KL price, inversion gives a reward up to a prompt constant. Under a correctly specified unit-scale Bradley–Terry population model, excess pair risk is an average of Bernoulli divergences. At an attainable global minimum the policy ratio relative to the Gibbs solution is constant on each connected component. The uniqueness claim needs a connected graph and realizability. A finite sample can also admit separation, even on a connected graph.

At β = 1 these particular empirical odds are consistent. Conditional on avoiding D the optimum is proportional to (6q_M, 2q_O, q_I). The probability of D is free. The [two policies in Step 2](../../book/saim/reference/ch06/step_02_edges.txt) allocate 2% and 60% to D, reach the same loss of 0.502121 nats per vote and give M probabilities 0.795895 and 0.324855. This is a constructed pair of optima. The actual training results follow.

| Child policy | Pair loss | Exact hit | Repeated opening | KL to q | Gap to count optimum |
| --- | ---: | ---: | ---: | ---: | ---: |
| SFT | 0.69315 | 0.53487 | 0.01731 | 0 | 0.29601 |
| DPO, tree | 0.50212 | 0.79250 | 0.02418 | 0.16411 | 0.07720 |
| DPO, flat | 0.50212 | 0.80407 | 0.00993 | 0.16715 | 0.10909 |
| DPO, tied counts | 0.50212 | 0.70152 | 0.13621 | 0.31378 | < 0.00001 |
| Four-pass PPO, 16-seed mean | 0.50218 | 0.70123 | 0.13616 | 0.31277 | 0.00001707 |

[Step 6](../../book/saim/reference/ch06/step_06_pipelines.txt) evaluates each seed separately before averaging. In Chapter 5, the mean stopped length is an exact conditional expectation. Only D adds a seventh position, so that length minus six recovers its probability. The exact hit and ice mass determine two other leaves. We check the reconstruction against the seed-zero logits and the recorded count scores, KL values and gaps for every seed.

* Each direct fit takes 256 full-batch steps of size one. The six counted rows per step give 1,536 row visits, equivalent to 7,168 decisive vote occurrences. There are zero fresh generations. The five tree offsets are shared by role across the two tags. The other fits use four leaf offsets or two tied coefficients.
* PPO shares the six-step Newton reward fit across seeds. Each child run draws 16 batches of 32, reuses the replies for four passes and takes 256 minibatch steps of eight, with step size 0.25. Both pipelines use β = 1. Matching the update count leaves different generation, scoring and optimization costs. No timing or memory advantage is estimated.
* The 9.13 percentage point advantage in exact hits for tree DPO has a standard error of about 0.015 points from PPO seed variation alone. There is no sampling uncertainty estimate over prompts, votes or human raters. The deterministic DPO fits use identical fixed data. The PPO mean gap has standard error 0.00000470.
* Equation 6.11 splits the objective gap into a Bernoulli divergence on D and a conditional divergence on the remaining replies. At the displayed precision the entire tree gap comes from D. With tied count features at β = 1 the DPO score difference reduces to the reward head’s linear score difference. Its fit nearly matches the count optimum without any rollout.
* On the held-out comparison, tree DPO predicts that M beats D with probability 0.514710 but generates M given their shared opening with probability 0.970392. Tied DPO and the count head predict a win probability of 1/7. A win fraction, a conditional generation probability and an exact hit answer separate questions. None measures unrestricted generation or transfer.

## Review of the supplied survey

We used the selected final manuscript, the [source index](../../docs/survey-index.csv) and the [import map](../../docs/import-map.csv). The relevant material is in §§6–7, 11.3 and 13, plus Appendices B, C.1–2, C.5–6, D.1 and E.4–5. The earlier PTFS direct-preference chapter supplied a comparison for input handling. The experiments here use the book’s original examples and files. The source snapshots remain unchanged.

| Source | Decision in the book |
| --- | --- |
| [Rafailov et al., §4 and Appendix A](https://arxiv.org/pdf/2305.18290v3) | Derive the inverse, specify coverage and distinguish population uniqueness from empirical separation. The illustrative margin 6.8 at β = 0.1 gives loss 0.409867 and slope −0.033626. |
| [DPO paper, Figure 2 and §6](https://arxiv.org/pdf/2305.18290v3) | The IMDb panel plots classifier reward against KL for GPT-2 large. The Reddit panel plots GPT-4 wins against human references versus temperature for GPT-J 6B. The approximate 61% and 57% at zero temperature have a common reference. Direct human comparisons in §6.4 used different settings. We give an original table. |
| [Rafailov et al., direct alignment overoptimization](https://arxiv.org/pdf/2406.02900) | Record both log probabilities and the relative margin. On step one the O/I margin improves by 5/28 while both log probabilities fall. Falling likelihood alone cannot settle utility. |
| [Gheshlaghi Azar et al., §5.2, Algorithm 1](https://proceedings.mlr.press/v238/gheshlaghi-azar24a/gheshlaghi-azar24a.pdf) | The two orientations before Eq. 17 and Algorithm 1 agree on the IPO target. The printed Eq. 17 introduces an extra factor of τ on the margin. See the [derivation check](../C020/ch06.md). With τ = 0.1, target 5 and margin 6.8, the unscaled squared error is 3.24 and its derivative is 3.6. |
| [Ethayarajh et al., §4.1, Eq. 7](https://proceedings.mlr.press/v235/ethayarajh24a.html) | The reference KL averages over prompts. Individual approval labels require additional information. The illustrative zero baseline gives KTO values 0.564636 and 0.603483. A distinct policy would have positive exact KL. |
| [Meng et al., §2.3, Eq. 6](https://arxiv.org/pdf/2405.14734) | Keeping the 60 and 80 denominators until the last step yields a SimPO logit of −0.515833 and loss 0.983962. Length averaging can reverse the order. |
| [Hong et al., §4](https://arxiv.org/pdf/2403.07691) | Use odds of geometric mean probabilities in ORPO. The preference term is 0.700982 before weighting and adding the chosen-text loss. |

The variant arithmetic uses fixed survey scores. We trained only the three DPO policies in this chapter.

## Reproduction and failure checks

Run from the repository root. The chapter scripts require only Python 3.10 or later. The last two checks use Node and PyTorch respectively.

```sh
mkdir -p build
python3 book/saim/tools/run_chapter.py 6 --check
python3 book/saim/ch06/01_main-chapter-code/step_04_cache.py --save build/dpo.json
python3 book/saim/ch06/01_main-chapter-code/step_06_pipelines.py --csv build/dpo-trace.csv
node tests/test_coverage.js
python3 book/saim/ch06/check_with_torch.py
```

The [unit tests](../../tests/test_dpo.py) check masks, label reversal, score offsets, gradients, curvature, disconnected comparisons and the saved PPO study. The [trajectory tests](../../tests/test_dpo_archive.py) check all 771 recorded states, the exact discrete corrections to the flow invariants and the KL split. The [figure checks](../../tests/test_dpo_plots.py) compare plotted coordinates to the data. The [tensor check](../../book/saim/ch06/check_with_torch.py) expands votes individually and differentiates all three runs. The maximum gradient discrepancy was 1.11 × 10⁻¹⁶.

The [offline exercise](../../book/saim/ch06/coverage.html) has a [control test](../../tests/test_coverage.js) covering both readers, three prices and 99 echo settings. We inspected the rendered chapter, exercises, answers and references. All 636 internal PDF links resolve. The full verification ran 110 tests and built the reading edition, map, revised survey figure, cumulative lab and Overleaf project. Replaying the extracted listings reproduced all 36 transcripts. The cumulative lab also reproduced the reward, control file, resumed PPO checkpoint, PPO study, DPO checkpoint and training trace byte for byte.
