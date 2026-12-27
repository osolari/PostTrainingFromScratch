# C007 · PPO on four replies

[Chapter 5](../../book/saim/latex_book_skeleton/chapters/ch05/chapter.tex) spans printed pages 103–132, starting on PDF page 120. Its [worked solutions](../../book/saim/latex_book_skeleton/chapters/ch05/solutions.tex) span pages 145–147. The 20 new [TikZ figures](../../book/saim/latex_book_skeleton/shared/figures/ch05) include an exact counterexample, diagrams of policy updates and measured training curves.

## Starting point and scope

For each tag we rebuilt all four stopped paths from the four-step SFT table and the two coefficients fitted to 28 constructed decisive votes in Chapter 3. The values, advantages, tokens and scores agree with the Chapter 4 file. Both earlier models remain frozen. The training comparison uses just the child. It conditions on M, O, I and D, which together have probability 0.04956256 under the parent. Each draw includes the stop and has at most seven predictions.

| File under `book/saim/reference/` | SHA-256 |
| --- | --- |
| [ch02/sft_parent.json](../../book/saim/reference/ch02/sft_parent.json) | `58666b29e4cf84d66aaff0c85e0ab8bd8224512c94042f20800793eb0e6b65f3` |
| [ch03/reward.json](../../book/saim/reference/ch03/reward.json) | `c5fd3f50e4d89e7f732c245d2806d550de565586044b21f4a44d0ce22314271b` |
| [ch04/control.json](../../book/saim/reference/ch04/control.json) | `79f3821dc0cb84a021fba42402acba6cd5e549b4494b2a387878c343945d40de` |
| [ch05/ppo.json](../../book/saim/reference/ch05/ppo.json) | `a9ffc7cffa67d49dbbfcd45afaf42b74f02ba2c2956b53f6f74fe2dd01a04778` |
| [ch05/study.csv](../../book/saim/reference/ch05/study.csv) | `6cef9d94c90a4c0318ba764880f9cb4845d1586865738cd184418f333fcdb254` |

The five policy logits come from the reference distribution. The two trainable critic entries start at the exact values 1.224526 and 1.847925 for the count head. The forced suffixes have known values throughout. This design deliberately gives the critic information about a continuation that the first batch missed. A learned critic starting without that information need not predict the same first update. The analytical optimum is used only for evaluation and diagnostics.

## Source review

The [survey index](../../docs/survey-index.csv) and [import decisions](../../docs/IMPORT.md) refer to the selected final manuscript. The following checks concern the adaptations in the book. The archive is preserved.

| Material | Interpretation and check |
| --- | --- |
| §§5.1–5.5 and Appendix B | Separate the old behavior probabilities, current actor and fixed SFT reference. Use a return with one terminal payment and one log-ratio charge per live position. A cut retains the successor value. |
| Appendix E.3 | The illustrative arithmetic 0.5 − 0.01 × 50 × 0.1 = 0.45 assumes the given mean covers all 50 positions. A path sum alone cannot identify the advantage at a particular token. |
| §5 and Appendix F.1 | In [Ouyang et al., Eq. 2, Appendix C.4 and Table 14](https://arxiv.org/pdf/2203.02155), 512 episodes give eight minibatches of 64 in one inner epoch. Our four passes and β = 1 are lab choices. The paper’s 71 ± 4 percent comparison refers to the 175B InstructGPT model against few-shot 175B GPT-3. It should not be attributed to 1.3B. Table 5.2 uses the published 175B zero-shot accuracy and F1 in their original scales. |
| Appendix F.2 | [Touvron et al., §3.2.3](https://arxiv.org/pdf/2307.09288#page=15) select the safety score on a tagged prompt or when that score falls below 0.15. The other branch uses helpfulness. Selecting and transforming a scalar reward leaves the policy support intact. |
| Appendix H.1–H.3 | Separate distance to the reference, distance to the reward optimum, proxy score, exact hits, conditional repetition and mass on a familiar sentence. A single training curve cannot identify all six effects. |

The performance difference argument specializes [Schulman et al., §2](https://proceedings.mlr.press/v37/schulman15.pdf) to deterministic edges, γ = 1 and a finite stopping time. With the behavior payments held fixed, the advantage sum telescopes. Restoring the policy dependence of the reward adds the negative divergence to the behavior policy. A single action ratio also leaves the reach probability of the prefix unchanged. Equation 5.8 accounts separately for both effects. The ascent objective follows [Schulman et al., Eqs. 7 and 9 and Algorithm 1](https://arxiv.org/pdf/1707.06347). The clipped surrogate is a lower bound on the unclipped surrogate. The same inequality need not hold for the improvement in the original objective.

## Checks on the worked example

| Evidence | Result |
| --- | --- |
| [Exact values](../../book/saim/reference/ch05/step_01_roles.txt) | The first action on M and D has advantage +0.623399. At the fork the advantages are −0.056165 and +1.735594. Conditioning on the fork gives mean zero. |
| [First batch](../../book/saim/reference/ch05/step_02_rollouts.txt) | The initial 32 draws contain 20 M, 7 O, 5 I and 0 D. Every live ratio is one. The stopped and shortened D records are separate tests. |
| [Targets](../../book/saim/reference/ch05/step_03_returns.txt) | At λ = 0.95 the opening estimates for M and D differ, at 0.570042 and 2.272214. All exact shaped returns at the optimum are 1.520532. |
| [Clipping](../../book/saim/reference/ch05/step_04_clip.txt) | Exact enumeration at collection recovers the Chapter 4 actor gradient. With the root fixed, d = 0.23 and 0.60 both yield +0.012016 clipped gain and zero derivative in d. Their true gains are +0.041017 and −0.220004. These are constructed probes. |
| [First round](../../book/saim/reference/ch05/step_05_train.txt) | The first eight shuffled replies give a positive repeat logit derivative of about 0.0006602. After four passes the conditional repeat chance rises from 0.03135 to 0.03161. The joint probability of D rises from 0.01731 to 0.02099. Most of the change comes from the opening. |
| [Scorer swap](../../book/saim/reference/ch05/step_06_pipeline.txt) | A separate batch of 32 using integer seed 0 contains one D. At λ = 1, with the same critic and records, changing only the terminal payment moves the repeat derivative from +0.053307 to −0.055167. The change equals −2 log(6) × (1 − d₀) / 32 before rounding. |

## Training and evaluation

Each of the six settings uses seeds 0–15, 16 rounds of 32 fresh draws, γ = β = 1, λ = 0.95, a minibatch size of eight, ascent rate 0.25, joint norm cap 0.5 and zero entropy weight. We sum over decisions and average over replies. We keep advantages unnormalized. The default clip width is 0.2. The separate draw and shuffle streams include the seed and round index. Matching the random numbers allows different answers under different policies.

| Setting | Steps per seed | Mean final gap | Exact hit | Ice mass |
| --- | ---: | ---: | ---: | ---: |
| One pass | 64 | 0.009534 | 0.73504 | 0.04328 |
| Four passes | 256 | 0.0000171 | 0.70123 | 0.03431 |
| Sixteen passes | 1,024 | 0.002437 | 0.70596 | 0.03169 |
| Four without ratio clipping | 256 | 0.00000638 | 0.70129 | 0.03397 |
| Guard | 256 | 0.00071 | 0.80520 | 0.03942 |
| Mix | 256 | 0.04378 | 0.63539 | 0.08598 |

Guard changes the reward and initial values, and measures the gap against its own optimum. Mix adds 0.3 times the mean log likelihood of M, O and I to each minibatch objective. Its gap still uses the original count optimum. Each run has 512 draws, with additional exact evaluations for the auxiliary term in Mix. The transcript reports paired standard errors across seeds. In this small example disabling ratio clipping gave a slightly smaller final gap than four clipped passes.

The count score increases from 1.65719 to 1.83329 between rounds 4 and 16 of the default setting. The exact hit probability falls from 0.77650 to 0.70123. Only D adds a seventh action. Length and repetition therefore encode the same statistic. The conditional M versus D check agrees with the separate constructed echo votes. It says nothing about O or I. An exact hit measures agreement with one demonstration, and ice mass measures retention of one familiar reply. Human preference, transfer and unrestricted generation remain untested.

## Reproduction

Use the [reader guide](../../book/saim/README_COMPANION_CODE.md) to save the PPO checkpoint and export the raw measurements. Run from the repository root.

```bash
make sources
python3 book/saim/tools/run_chapter.py 5 --check
make check
node tests/test_clipping.js
python3 book/saim/ch05/check_with_torch.py
make verify
```

Only the optional tensor comparison requires PyTorch. The [PPO tests](../../tests/test_ppo.py) check exact and finite-difference gradients, prefix shifts, nonfinite padding, bootstrapping, clipping, the norm cap, a scorer swap and restart. The [study tests](../../tests/test_ppo_study.py) reproduce the 1,632 rows of measurements, reconstruct the distributions from three columns, verify the gap via the log partition and check all 170 plotted coordinates in Figures 5.17 and 5.18.

All 90 tests passed. Independent automatic differentiation agreed within 2.22 × 10⁻¹⁶ on actor and critic gradients and 3.56 × 10⁻¹⁵ on the scalar objective. The offline lab checks cover both readers, two behavior policies, three clip widths, 401 logit shifts and the controls. Static previews were inspected at desktop and phone widths. The interactive checks use a simulated document.

A fresh Overleaf extraction compiled locally and all 30 listing programs reproduced their transcripts. Replaying the extracted lab with Python 3.12 reproduced the saved reward, control, PPO checkpoint after an eight-round restart and study CSV byte for byte. The 166-page PDF has 521 internal links. All targets resolved, including the 75 exercise and solution pairs in both directions. The chapter and solution pages were inspected after rendering.
