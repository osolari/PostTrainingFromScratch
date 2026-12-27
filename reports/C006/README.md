# C006 · Credit for the first word

[Chapter 4](../../book/saim/latex_book_skeleton/chapters/ch04/chapter.tex) occupies printed pages 76–102. The [solutions](../../book/saim/latex_book_skeleton/chapters/ch04/solutions.tex) occupy pages 112–114. All 18 figures are editable TikZ drawings. The reading edition contains 131 PDF pages. Chapter 4 starts on PDF page 91.

## What is being optimized?

Both tags reuse [the SFT table](../../book/saim/reference/ch02/sft_parent.json) and [the reward head](../../book/saim/reference/ch03/reward.json) from C005. The four replies, including their stops, have combined mass 0.04956256 under the parent. The reference q conditions on that event. For the child, H is “Air”. The first two words of the exact demonstration M have advantages +0.623399 and −0.056165 at q. The echo D scores higher because a feature counts repetitions. No comparison in the fit involves D.

The [control snapshot](../../book/saim/reference/ch04/control.json) stores all four paths per tag, the reference distribution, exact expected values before each action and at termination, the rewards, the advantages at q and the analytic distribution at β = 1. Values use γ = 1 and the true terminal zero. There is no truncation. The KL contribution is zero at initialization. The two filtered copies from Chapter 3 stay outside this comparison.

| File under `book/saim/reference/` | SHA-256 |
| --- | --- |
| `ch02/sft_parent.json` | `58666b29e4cf84d66aaff0c85e0ab8bd8224512c94042f20800793eb0e6b65f3` |
| `ch03/reward.json` | `c5fd3f50e4d89e7f732c245d2806d550de565586044b21f4a44d0ce22314271b` |
| `ch04/control.json` | `79f3821dc0cb84a021fba42402acba6cd5e549b4494b2a387878c343945d40de` |

## Reading the supplied survey

The [index](../../docs/survey-index.csv) gives the original TeX locations. The archive remains unchanged. The chapter uses the following adaptations.

| Survey material | Check and adaptation |
| --- | --- |
| §§2.1, 8.1 | With no intervening feedback, γ = 1 and a terminal reward, the bandit and the prefix tree agree on expected reward when their leaf distributions agree. Locally masking invalid words produces a different law. |
| §§2.2, 13 and C.1 | Restrict the optimization to reference support. Verify the boundary by the KL gap identity. In the zero-price limit the relative masses of tied maximizers survive. Separate an optimum over distributions from the reachable family and from any convergence claim. |
| §§2.4, 5.3, Appendix B and E.3 | Give the stop both its reward and any KL charge. Compute TD residuals over every token. The false prediction at the doubled opening moves a residual one step later. The smaller λ values can give a biased gradient for this critic. With exact values all λ have the same expected gradient. |
| §§8.3, 13.1 and C.3–C.4 | Remove the blanket variance ordering. For K independent replies and unnormalized advantages, the gradient using the inclusive sample mean is exactly (K−1)/K times the leave-one-out estimate for K > 1. A variance comparison alone would favor shrinkage. The trace-minimizing baseline depends on squared score norms. |
| §13.3 and E.3 | Keep the comparison model's extrapolation visible while solving its objective. Reserve the supplied 50-token illustration and clipped PPO update for the next chapter. No external model results are claimed. |

The chapter's score-function and visitation arguments specialize [Williams, §5](https://people.cs.umass.edu/~barto/courses/cs687/williams92simple.pdf) and [Sutton et al., Theorem 1](https://papers.nips.cc/paper/1999/file/464d828b85b0bed98e80ade0a5c43b0f-Paper.pdf) to a finite stopped tree. The weighted baseline is derived in disjoint Euclidean logit blocks, with [Greensmith et al.](https://jmlr.org/papers/v5/greensmith04a.html) as the variance-reduction reference. The trace retains the full last-horizon weight in [Schulman et al., §3](https://arxiv.org/pdf/1506.02438). The comparison uses [Ahmadian et al., §2.2](https://arxiv.org/pdf/2402.14740) for the leave-one-out construction and [Rafailov et al., §4 and Appendix A.1](https://arxiv.org/pdf/2305.18290) for the KL optimum and its inversion.

## Numerical review

| Evidence | Result |
| --- | --- |
| [Tree](../../book/saim/reference/ch04/step_01_tree.txt) | On both tags the matched opening has probability 0.552175. Local masking gives 0.439889. The original table uses previous word and reader. The conditioned tree uses the full prefix. |
| [Score identity](../../book/saim/reference/ch04/step_02_scores.txt) | Exact gradients for the root, start weight and reader weight are 0.344225, 0.344225 and 0.390634 for the matched cue. Central differences and independent differentiation include the menu normalizer. |
| [Baselines](../../book/saim/reference/ch04/step_03_values.txt) | On the child tree the one-draw covariance traces for zero, value, optimal and constant-four baselines are 0.960105, 0.324759, 0.139417 and 6.021927. All four expected gradients agree. |
| [Critic error](../../book/saim/reference/ch04/step_04_gae.txt) | The critic mistakes only HH for H. With λ = 0 the expected repeat coordinate falls from 0.030041 to 0.000942. λ = 1 removes this error. Four exact paths supply the expectation and covariance. |
| [Control](../../book/saim/reference/ch04/step_05_gibbs.txt) | D and M have equal probability at β ≈ 0.522256. At β = 0.5 the mean proxy score rises to 2.68960 while the chance of M falls below its reference level. |
| [Sampling and training](../../book/saim/reference/ch04/step_06_control.txt) | At q, 4,096 batches of size 1 and 32 use seed 42 separately. Baselines share draws for each size. The separate optimizer takes 200 deterministic exact ascent steps of size one at β = 1 on the child's five logits. The gap is about 1.96 × 10⁻¹¹. Neither original checkpoint changes. |

## Verification

- `make sources` and `make verify` checked the source hashes, the SAIM components, the 24 reader transcripts, the register and all 75 Python tests. The standalone Overleaf archive compiled after fresh extraction. The lab replayed all four chapters. A second replay of the published listing copies matched the transcripts. The saved reward and control snapshots rebuilt byte for byte with Python 3.12.
- [Independent checks](../../tests/test_control.py) enumerate shared prefixes, check both parameterizations, test the critic error and support failures, and reproduce all points on the crossing and training plots. They also reproduce the matched-KL comparison with best of five in Exercise 4.15.
- All four JavaScript checks passed. The [new check](../../tests/test_control.js) covers both readers, both rewards, the controls and all 791 slider settings. It checks the generated values and markup in Node. Static previews covered widths of 320, 390, 760 and 1050 pixels. The local browser failed to start under macOS, so the live layout remains unverified.
- All four optional tensor checks ran on CPU. The [Chapter 4 check](../../book/saim/ch04/check_with_torch.py) compares both tags, all table weights, five tree logits and the regularized objective with double-precision automatic differentiation. Maximum absolute discrepancy across these checks was below 2.4 × 10⁻¹⁶.
- Inspected the rendered chapter, figures, solutions and front matter. Checked 417 internal PDF links, including visual-index destinations and both directions of the 60 exercises. The book built without layout warnings.

## Scope for the next chapter

The fitted counts come from constructed votes. Exact agreement with one demonstration is an independent textual criterion, with no evidence of transfer or human preference. The controlled optimizer has access to every leaf, reward and probability. PPO must estimate updates from a behavior policy and keep it distinct from the frozen reference. Reuse the saved values only at the corresponding policy. When extending to all 16 next tokens, revisit the support, termination rule, score range and comparison budget.
