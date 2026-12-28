# C009 · RLOO and GRPO on the sky question

[Chapter 7](../../book/saim/latex_book_skeleton/chapters/ch07/chapter.tex) spans printed pages 166–197, beginning on PDF page 186. The [worked solutions](../../book/saim/latex_book_skeleton/chapters/ch07/solutions.tex) span pages 216–218. The chapter adds 27 [editable figures](../../book/saim/latex_book_skeleton/shared/figures/ch07), two tables, 15 exercises and six runnable programs.

## Provenance and estimand

We retain the [four-step SFT parent](../../book/saim/reference/ch02/sft_parent.json) and [count head](../../book/saim/reference/ch03/reward.json) fitted on 28 decisive constructed votes. We check all [exact paths](../../book/saim/reference/ch04/control.json) before training. Chapter 5’s [PPO study](../../book/saim/reference/ch05/study.csv) supplies all 16 four-pass trajectories. Chapter 6’s [tree DPO fit](../../book/saim/reference/ch06/dpo.json) supplies the deterministic offline endpoint. All are unchanged. Their hashes appear in the [previous review](../C008/README.md).

Restrict each model to the same four stopped replies for the child. M is the five-word demonstration. D doubles the opening. O answers the other audience and I is the familiar ice sentence. Together these have probability 0.04956256 under SFT. Each post-training run starts at the conditional SFT policy. Exact hit is the probability of M. The independent check asks how often an Air opening continues cleanly, the behavior favored by all four constructed votes on the held-out echo comparison. The prompt label `again` is invisible to this model. This tests a withheld comparison, with no evidence about unseen questions or human raters.

## Exact calculations

* The first eight draws before shuffling in PPO seed zero are MMMIMMMI. The estimated repeat derivative is −0.012035. Under the capped first RLOO update its conditional probability falls to 0.031179 while its joint probability rises to 0.018117.
* At the initial policy, the [165 weighted histograms](../../book/saim/reference/ch07/step_03_rloo.txt) produce a negative repeat gradient with probability 0.861319. Groups missing the repeat contribute −0.009033 to the mean. The others contribute +0.039074. The sum agrees with the exact policy gradient. Equation 7.4 calculates the entire covariance matrix, including the cost of estimating the return mean.
* To compare before training we evaluate all four estimators on the same groups. The initial PPO critic is exact. Its trace of actor covariance is 0.0403910 versus 0.0606361 for RLOO. Both have the same expected gradient. Standardization changes the expected direction. Length weighting changes it again. A comparison using only the trace would be scale dependent.
* At the Gibbs optimum all shaped returns coincide. RLOO vanishes. The [GRPO diagnostic](../../book/saim/reference/ch07/step_04_grpo.txt) gives a norm of 0.0219100 for the mean frozen-batch derivative on fresh groups. We keep raw reward standardization, old-policy token ratios and the explicit sampled penalty separate. No claim about convergence follows from this one derivative.

## Training and controls

The [measurement file](../../book/saim/reference/ch07/groups.csv) contains 1,536 block records, six online schedules × 16 seeds × 16 blocks. Its SHA-256 is `9964949fa943ffdb9602bdd8042e68663544d24ca646bf61c75aeed75cc41559`. Each block has the 32 sampled leaf identifiers in order. All online runs use Chapter 5’s uniform streams, the five-logit actor, temperature one, rate 0.25, norm cap 0.5 and β = 1. Once policies move, the same uniform numbers need not select the same answers. Metrics are exact expectations for the current model.

| Policy | Updates | Mean fresh tokens | Exact hit | Repeat | Clean given opening | Gap to count optimum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SFT | 0 | 0 | .53487 | .01731 | .96865 | .29601 |
| PPO, four passes | 256 | 3117.94 | .70123 | .13616 | .83740 | .00001707 |
| RLOO | 64 | 3098.56 | .73497 | .09626 | .88422 | .00953 |
| GRPO, fresh | 64 | 3085.62 | .74118 | .02847 | .96301 | .08857 |
| GRPO, four passes | 256 | 3091.62 | .76113 | .06201 | .92457 | .03583 |
| GRPO, divisor six | 256 | 3092.94 | .75166 | .07290 | .91151 | .02781 |
| GRPO, token sum | 256 | 3111.88 | .61877 | .19246 | .76197 | .03757 |
| Tree DPO | 256 | 0 | .79250 | .02418 | .97039 | .07720 |

Each online run spends 512 fresh replies. RLOO and the fresh GRPO control use each group of eight once. The main GRPO fit freezes four groups per collection before shuffling and makes four passes in minibatches of eight. Its clip radius is 0.2. PPO also uses four passes with the original GAE and two critic entries. The common reward fit took six Newton steps. Tree DPO used 1,536 counted pair visits at rate one without sampling. Equal draw counts leave update counts, token counts and costs different. Five double-precision actor values occupy 40 bytes. The PPO critic adds 16 bytes. We report these payloads separately from any hardware footprint. No peak process memory or runtime savings were measured.

[Paired differences](../../book/saim/reference/ch07/step_06_groups.txt) use the sample standard deviation of 16 within-seed differences divided by four. Main GRPO minus RLOO is +2.62 percentage points in exact hits with SE 0.36 (rounding corrected in the [derivation review](../C019/ch07.md)). Matching their one-use schedule gives +0.62 points with SE 0.30. Changing only the echo divisor from seven to six costs 0.95 points. Changing every divisor from six to one costs an additional 13.29 points at fixed nominal rate. The sum control triggered 2,247 clipped nonzero gains versus 45 for the main GRPO fit. The results describe these settings, with no prompt-level uncertainty estimate.

## Source review

The [import map](../../docs/import-map.csv) and [source index](../../docs/survey-index.csv) locate §§8 and 11.5 and Appendices B, C.3–4 and E.6 of the final supplied survey. The previous PTFS chapter 11 runner contains a placeholder. No result uses it. We left the original manuscript, artwork, engineering snapshots and verifier unchanged.

| Primary source | Adaptation or correction |
| --- | --- |
| [Kool, van Hoof and Welling](https://wouterkool.github.io/publication/buy-4-samples-free-baseline/) and [Ahmadian et al., §§2–3](https://aclanthology.org/2024.acl-long.662.pdf) | Condition on other independent draws. Independence suffices for score orthogonality. Conditional on a fixed prompt those other rewards are independent of the focal return. The centered estimator has smaller covariance by a known scalar but shrinks the mean. There is no uniform ordering against zero baseline. |
| [ReMax, Li et al.](https://proceedings.mlr.press/v235/li24cd.html) | Greedy decoding chooses one token at a time. A constructed four-leaf policy separates the greedy continuation from the most probable sequence. Count the extra decode. |
| [DeepSeekMath, §§4.1–4.2, Eqs. 3–4](https://arxiv.org/pdf/2402.03300) | Apply both gain and sampled KL inside the token mean. State the population SD and zero branch as local conventions. The value identity at one prefix and the derivative with actions held fixed are different. The four-pass comparison matches our PPO schedule. The paper used one policy update per exploration stage. |
| [REBEL, Algorithm 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/5df1d92b478716877f774b82943477b3-Paper-Conference.pdf) | Include the previous iterate in both log ratios. The target change of log odds is η times the reward difference. Specify the support and realizability required for the exact mirror step. No REBEL model was trained. |
| [Ahmadian et al., Table 1](https://aclanthology.org/2024.acl-long.662.pdf) and [DeepSeekMath, Table 5](https://arxiv.org/pdf/2402.03300) | The former compares wins against dataset answers using GPT-4 at the highest-test-reward checkpoint. The latter reports math accuracy after a change of training stage. Neither supplies a direct PPO versus GRPO win rate. The [TRL implementation measurements](https://huggingface.co/blog/putting_rl_back_in_rlhf_with_rloo) have their own hardware and model settings. |

E.6 supplies six correct radii among eight. The exact population SD is √3/4. A failure has standardized weight −√3. We use 5 and −6 as the two illustrative incorrect answers. A constant group zeros the relative term, and a second test away from the reference checks the remaining penalty. Chapter 8 will examine how an answer became a number.

## Reproduction

```sh
python3 book/saim/tools/run_chapter.py 7 --check
python3 book/saim/ch07/01_main-chapter-code/step_06_groups.py --csv my-groups.csv
cmp my-groups.csv book/saim/reference/ch07/groups.csv
node tests/test_groups.js
python3 book/saim/ch07/check_with_torch.py
make verify
```

The [estimator tests](../../tests/test_groups.py) cover all entries of the covariance matrix, invalid sizes, copied draws, greedy decoding, clipping, gradients and ties. The [study tests](../../tests/test_groups_study.py) replay the measurement file, independently reconstruct the objective, check the visual coordinates and reject malformed inputs. The optional tensor check differentiates both audiences and checks all 65,536 ordered groups at three policies. Maximum errors were 1.17 × 10⁻¹⁵ for RLOO gradients and moments and 4.44 × 10⁻¹⁶ for the GRPO gradient.

The [lab tests](../../tests/test_groups.js) check every ordered sky and binary group, simulate the controls and verify the reference against the original 288 weights. We reviewed static layouts at four widths. A live browser was unavailable. We inspected the rendered PDF and checked all 737 internal links, including links in both directions for the 105 exercises and solutions. Full verification passed 127 tests and built the PDF, cumulative companion, map, revised survey figure and extracted Overleaf project.
