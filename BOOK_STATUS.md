# Book status

**C009 · Reinforcement learning without a critic · Local draft**

The 241-page reading edition uses the supplied final survey and SAIM Technical Book v1.2. The preface, introduction and first seven chapters assume familiarity with probability, statistical inference and linear algebra. The original source archives are unchanged.

| Area | Ready | Remaining |
| --- | --- | --- |
| Manuscript | Preface, introduction, Chapters 1–7, 131 figures, 14 tables, 105 linked solutions and 39 references | Chapters 8–12 and remaining appendices |
| Companion | 42 standard-library programs and transcripts, seven offline labs, seven optional tensor checks, saved policies, reward model, exact values and paired studies | 30 section tasks |
| Scientific source | 46 files mapped and 936 source locations indexed in the selected survey | Adapt remaining material and check figure provenance |
| Evidence | Three sentences, two tags, masked training, rank-one adaptations, comparison fitting, filtered updates, policy gradients, KL control, PPO, DPO, RLOO and GRPO | Verifier behavior, transfer and human judgments |
| Review | Reader PDF, Overleaf archive, cumulative lab, method map and separate survey with revised Figure 1 | Author review and subsequent editions |

## What changed in Chapter 7?

[Chapter 7](book/saim/latex_book_skeleton/chapters/ch07/chapter.tex) starts on printed page 166, PDF page 186. RLOO moves the repeat logit down in 86.13% of eight-reply groups at the SFT parent. The expectation is positive. Figures 7.11–7.12 resolve the sign by enumerating all 165 group compositions. In the [offline lab](book/saim/ch07/groups.html) a single new reply can remove the advantage of six unchanged answers.

The [training study](book/saim/reference/ch07/groups.csv) preserves all 16 seeds and the same stream of 512 fresh draws per online run. Mean exact hits on the child menu reach 73.50% with RLOO and 76.11% with GRPO versus 70.12% with PPO. Chapter 6’s tree DPO fit gives 79.25% from the stored pairs alone. PPO is closest to the regularized count optimum. Figures 7.23–7.26 show timing, repeat mass, paired differences and the length controls. These are conditional probabilities on four replies carrying 4.96% of the original SFT mass.

## The starting point for Chapter 8

Keep the [group estimators](book/saim/ch07/01_main-chapter-code), common random draws and budget accounting. Replace the scorer on a task for which a checker can be independently audited. The eight radii in Section 7.5 start after extraction. Test what happens when extracting an answer is itself part of the problem. Preserve historical verifier behavior in a separate comparison and account for ties, rejected generations and incomplete outputs.

See the [plan](BOOK_PLAN.md), [section register](book/saim/section_data/section_status.csv), [migration notes](docs/IMPORT.md) and [C009 review](reports/C009/README.md).
