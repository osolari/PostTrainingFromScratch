# Book status

**C007 · Reinforcement learning from human feedback with PPO · Local draft**

The 166-page reading edition uses the supplied final survey and SAIM Technical Book v1.2. The preface, introduction and first five chapters assume familiarity with probability, statistical inference and linear algebra. The source archives are unchanged.

| Area | Ready | Remaining |
| --- | --- | --- |
| Manuscript | Preface, technical introduction, Chapters 1–5, 79 figures, 10 tables, 75 linked solutions and 35 references | Chapters 6–12 and remaining appendices |
| Companion | 30 standard-library programs and transcripts, five offline exercises, five optional tensor checks, a frozen SFT model and scorer, exact paths and a PPO checkpoint | 42 section tasks |
| Scientific source | 46 files mapped and 936 source locations indexed in the selected survey edition | Adapt each remaining item alongside its chapter and check figure provenance |
| Evidence | Three sentences, two tags, masked training, rank-one adaptations, comparison fitting, selection laws, filtered updates, policy gradients, KL control and sampled PPO with 16 seeds | Direct preference fitting, transfer and human judgments |
| Review | Reader PDF, Overleaf archive, cumulative lab, method map and separate survey with revised Figure 1 | Author review and subsequent editions |

## What changed in Chapter 5?

[Chapter 5](book/saim/latex_book_skeleton/chapters/ch05/chapter.tex) begins on printed page 103, PDF page 120. The first 32 draws contain no doubled opening. Its probability rises anyway. The [offline lab](book/saim/ch05/clipping.html) follows the two contributions to the gradient. Figure 5.12 gives two policies with identical clipped gains and opposite changes in the true objective. Figures 5.17 and 5.18 use the [recorded runs](book/saim/reference/ch05/study.csv).

## The starting point for Chapter 6

Use the same [SFT policy](book/saim/reference/ch02/sft_parent.json), six constructed comparison rows and independent checks. The PPO pipeline fitted the [reward head](book/saim/reference/ch03/reward.json) on 28 decisive votes, then sampled 512 replies per seed for the child. Preserve the [exact target and paths](book/saim/reference/ch04/control.json) and [seed-zero PPO result](book/saim/reference/ch05/ppo.json) as comparison points. Start DPO at the supervised reference. Account separately for votes, scorer fitting, fresh generations and optimizer steps.

The four stopped replies contain 4.96% of the original probability per tag. D never enters a fitted pair. Check which log ratios the comparison graph determines before attributing any change in D to the observations. An exact hit on this menu supplies no evidence of generalization to new questions.

See the [plan](BOOK_PLAN.md), [section register](book/saim/section_data/section_status.csv), [migration notes](docs/IMPORT.md) and [C007 review](reports/C007/README.md).
