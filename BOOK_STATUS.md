# Book status

**C008 · Direct preference optimization · Local draft**

The 203-page reading edition uses the supplied final survey and SAIM Technical Book v1.2. The preface, introduction and first six chapters assume familiarity with probability, statistical inference and linear algebra. The original source archives are unchanged.

| Area | Ready | Remaining |
| --- | --- | --- |
| Manuscript | Preface, technical introduction, Chapters 1–6, 104 figures, 12 tables, 90 linked solutions and 36 references | Chapters 7–12 and remaining appendices |
| Companion | 36 standard-library programs and transcripts, six offline labs, six optional tensor checks, frozen SFT and reward models, exact paths, PPO and DPO checkpoints | 36 section tasks |
| Scientific source | 46 files mapped and 936 source locations indexed in the selected survey | Adapt the remaining material and check figure provenance |
| Evidence | Three sentences, two tags, masked training, rank-one adaptations, comparison fitting, selection laws, filtered updates, policy gradients, KL control, sampled PPO with 16 seeds and three direct fits | Group estimators, transfer and human judgments |
| Review | Reader PDF, Overleaf archive, cumulative lab, method map and separate survey with revised Figure 1 | Author review and subsequent editions |

## What changed in Chapter 6?

[Chapter 6](book/saim/latex_book_skeleton/chapters/ch06/chapter.tex) begins on printed page 133, PDF page 151. Figure 6.1 shows the missing comparison. The [offline lab](book/saim/ch06/coverage.html) lets the reader change the probability of the doubled opening while every observed win fraction stays fixed. Figures 6.21–6.22 compare [three direct fits](book/saim/reference/ch06/trace.csv) with the [16 saved PPO runs](book/saim/reference/ch05/study.csv) and locate the gap to the regularized count optimum.

Tree DPO gives the child’s demonstration probability 79.25% versus 70.12% for PPO on average. PPO is closer to the count optimum. Giving DPO the reward head’s feature map almost reproduces that optimum. The votes are constructed, and all three results condition on a menu carrying 4.96% of the SFT probability.

## The starting point for Chapter 7

Can we estimate the update from fresh replies without training a critic? Start at the same [SFT policy](book/saim/reference/ch02/sft_parent.json). Reuse the [count head](book/saim/reference/ch03/reward.json), [exact control calculation](book/saim/reference/ch04/control.json) and [PPO sampler](book/saim/ch05/01_main-chapter-code). Compare RLOO and GRPO on common groups before the policies diverge. Keep the [DPO policy](book/saim/reference/ch06/dpo.json) for evaluation. Record response and token budgets, the treatment of constant rewards and the effect of any normalization.

See the [plan](BOOK_PLAN.md), [section register](book/saim/section_data/section_status.csv), [migration notes](docs/IMPORT.md) and [C008 review](reports/C008/README.md).
