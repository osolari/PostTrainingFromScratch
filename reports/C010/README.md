# C010 · Which sky answers does the checker reward?

[Chapter 8](../../book/saim/latex_book_skeleton/chapters/ch08/chapter.tex) occupies printed pages 198–230, starting on PDF page 219. The [worked solutions](../../book/saim/latex_book_skeleton/chapters/ch08/solutions.tex) occupy printed pages 252–254. The chapter adds 27 [editable figures](../../book/saim/latex_book_skeleton/shared/figures/ch08), one table, 15 exercises and [six programs](../../book/saim/ch08/01_main-chapter-code).

## What is being estimated?

The question is how changing the terminal payment affects the probability of a legal word play after 512 attempts from the same child policy. Each of the five words in the child demonstration must appear exactly once in any order, followed by a stop. The card is a constructed requirement. It gives the strict rule access to information absent from the 28 constructed decisive training votes. The count head never saw the doubled opening in its fitting pairs. No additional labels or new model weights enter this comparison.

The [supervised parent](../../book/saim/reference/ch02/sft_parent.json) and [fitted count head](../../book/saim/reference/ch03/reward.json) are unchanged. On the Chapter 4 menu M is the original child reply, O the other sky explanation, I the ice sentence and D the original with two copies of Air. Conditional SFT probabilities are (0.534866, 0.294523, 0.153302, 0.017309). The menu carries 0.04956256 of unrestricted SFT mass. The training policy sees a child tag and its position on this tree. It has no input for a new instruction.

* On the four leaves only M passes the strict verifier V. The ordered hit audit agrees exactly. The loose set test L also admits D, so its overstatement of success is exactly the current probability of D. The length test F accepts M, O and I. The bonus uses L + 0.1 F.
* On the full SFT parent, [enumeration of all 120 legal paths](../../book/saim/reference/ch08/step_01_contract.txt) gives 0.02657952 for V, versus 0.02650934 in the printed order. An independent recursion over unused words agrees. The unrestricted parent is evaluated before training only.
* On the ice card the frozen strict run yields 5.997% success against 15.330% at SFT. The new checker observes the instruction while the policy cannot. This is a limit on conditioning. It supplies no evidence of semantic transfer.

## How a payment changes the gradient

At the first collection, the clipped token ratios are one and the reference penalty has zero derivative. Equation 8.3 conditions on the vector of binary verdicts. The mean GRPO gradient is a binomial factor times the difference of the conditional means of the sequence score divided by path length. The binary formula agrees with the enumerated derivative for every assignment of pass and fail to four leaves, at two initial policies and two group sizes.

For the loose rule, the expected repeat derivative is negative solely because the pass paths have six and seven predictions. A common divisor restores cancellation at the fork. The [exact means](../../book/saim/reference/ch08/step_04_signal.txt) for count, strict and loose are +0.0028314, −0.0047973 and −0.0003330 on the repeat logit. Chapter 4's exact sequence optimum would leave the conditional repeat probability unchanged for the loose rule. The difference helps distinguish the sequence objective from the actual surrogate.

## Training ledger

The five central comparisons call [Chapter 7’s online GRPO loop](../../book/saim/ch07/01_main-chapter-code/step_06_groups.py) directly. Each starts at the SFT menu, which remains the reference. The actor has five logits. Every collection forms four groups of eight before shuffling, population standardizes their raw scores, then takes four passes with minibatches of eight. Ties have zero relative weight. The explicit sampled reference penalty remains. Temperature and reference price are one, clip radius 0.2, learning rate 0.25 and gradient norm cap 0.5. Each seed uses 16 collections, 512 attempts and 256 updates.

The [study file](../../book/saim/reference/ch08/swap.csv) has 3,072 records covering 12 conditions × 16 seeds × 16 blocks. Its SHA-256 is `fa997306b0ee55022da13841cd9599421d6c6e0208fa29aea48fb7db82c327c0`. All 256 learned blocks reproduce Chapter 7’s [GRPO records](../../book/saim/reference/ch07/groups.csv), matching draw identities exactly and finite metrics within 1e−11. The streams are shared by seed and block. Each policy draws from its own current distribution.

| Payment | Mean M | Mean D | Mean clean given Air | Set pass | Length pass | Mean learned score | Mean KL to SFT | Tokens per run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SFT | .53487 | .01731 | .96865 | .55217 | .98269 | 1.22453 | .00000 | 0 |
| Count | .76113 | .06201 | .92457 | .82314 | .93799 | 1.67014 | .18544 | 3091.62 |
| Strict | .81746 | .01462 | .98243 | .83208 | .98538 | 1.59191 | .17998 | 3083.06 |
| Loose | .81279 | .02662 | .96828 | .83941 | .97338 | 1.62303 | .18731 | 3086.25 |
| Length | .52747 | .00950 | .98231 | .53697 | .99050 | 1.18984 | .00256 | 3080.00 |
| Bonus | .81779 | .02140 | .97450 | .83919 | .97860 | 1.61356 | .18756 | 3085.12 |

Evaluation sums exact final leaf probabilities. The conditional column averages the clean fraction computed separately per seed. The [paired analysis](../../book/saim/reference/ch08/step_06_swap.txt) estimates uncertainty from the sample standard deviation of seed differences divided by four. Strict minus count gives +5.633 percentage points of M (SE 0.416) and −4.739 points of D (SE 0.334). These errors cover training randomness at this prompt. The data, scorer and menu are fixed. The bonus comparison is close in hits, with strict minus bonus at −0.033 points (SE 0.086).

The seven controls retain the attempted-draw budget. Groups of four or sixteen keep minibatches at eight. Temperature 1.3 changes the behavior law in both rows of the policy and that law stays in the denominator for all four passes. Limiting generation to six removes the deterministic stop on D. Dropping groups with cuts removes 1,528 attempts from updates across 16 seeds. Dropping ties without refill removes 1,112. The curriculum uses the loose test for eight blocks and the strict test thereafter. These variants have different effective workloads.

## Survey review

| Source | Editorial decision |
| --- | --- |
| Survey §9, Appendix E.8 | Retain the minimizer 2 and minimum 3 separately. Use a bounded exact-rational field and a visible prefix as a format proxy. The two unformatted examples must both be wrong to reproduce the reported zero scores. The 16 scores have mean .775 and variance .233125. Divide by the unrounded standard deviation. Add the correct unformatted seventeenth response. Neither 400 tokens nor the 0.1 bonus is a measured R1 setting. |
| Survey Appendices F–G | Test malformed fields, conflicting declarations, exact units, inclusive tolerance and four equivalent forms under an unexpected prefix. The result is a parser diagnostic. Preserve the [historical PTFS grader](../../src/ptfs/tasks/verifier.py) and run the [two contracts side by side](../../tests/test_rlvr_checkers.py). The earlier RLVR project scaffold is outside the training path. |
| [DeepSeek-R1, §§2.2–2.3, Figure 2, Table 2](https://arxiv.org/pdf/2501.12948v1) | Separate R1-Zero’s rule-based run from R1’s cold start, reasoning RL, selection, fresh supervised fit and mixed RL. Distinguish pass@1 estimated with repeated draws from consensus over 64 responses. |
| [DAPO, equations 7–13 and Algorithm 1](https://arxiv.org/pdf/2503.14476) | Relate asymmetric clipping, refill, token pooling and the soft length penalty to distinct decisions. The local mixed-only variant has no refill and retains a reference penalty. |
| [VAPO, §§4–5](https://arxiv.org/pdf/2504.05118) | Separate the critic and policy trace parameters. Explain why the reported length-dependent choice would be outside the usual GAE range on the tiny replies. Neither system was retrained. |

## Reproduction

```sh
python3 book/saim/tools/run_chapter.py 8 --check
python3 book/saim/ch08/01_main-chapter-code/step_06_swap.py --csv my-swap.csv
cmp my-swap.csv book/saim/reference/ch08/swap.csv
node tests/test_verifier_lab.js
python3 book/saim/ch08/check_with_torch.py
make check
make verify
```

Only the independent tensor check requires PyTorch. It sums all 65,536 ordered groups in CPU float64 and replays the first block of two seeds under all five payments, covering 160 minibatch gradients. The largest discrepancy including the tiny bonus probe is 6.15e−14. The [figure tests](../../tests/test_rlvr_plots.py) check the embedded paths, paired contrasts, stacked bars, group sizes and filtering totals against the saved trace.

The [offline verifier](../../book/saim/ch08/verifier.html) needs no network. Its [Node checks](../../tests/test_verifier_lab.js) exercise all 120 orders, all 165 group histograms for each binary rule and simulated controls. Static layout checks covered widths 320 through 1,050 pixels. Live browser interaction has not been independently checked.
