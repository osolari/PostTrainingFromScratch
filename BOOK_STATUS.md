# Book status

**C005 · Learning a reward function · Local draft**

The 100-page reading edition uses the supplied final survey and the original SAIM Technical Book v1.2 design. The preface, introduction and first three chapters assume fluency in probability, statistical inference and linear algebra. The original archives remain intact.

| Area | Ready | Remaining |
| --- | --- | --- |
| Manuscript | Preface, technical introduction, Chapters 1–3, 41 figures, 7 tables, 45 linked solutions and 29 references | Chapters 4–12 and remaining appendices |
| Companion | Eighteen standard-library programs and transcripts, three offline exercises, three optional tensor checks and two checkpoints | 54 section tasks |
| Scientific source | 46 files mapped and 936 source locations indexed in the selected survey edition | Adapt each remaining item alongside its chapter and check figure provenance |
| Evidence | Three sentences, two tags, masked training, rank-one adaptations, comparison fitting, exact selection laws and filtered updates | Transfer, human judgments and policy optimization |
| Review | Reader PDF, Overleaf archive, cumulative lab, method map and separate survey with revised Figure 1 | Author review and subsequent editions |

## The starting point for Chapter 4

Load the [four-step SFT policy](book/saim/reference/ch02/sft_parent.json) and the [fitted count head](book/saim/reference/ch03/reward.json). Keep the two copied policies trained on selected answers separate from the original. The six stored rows are constructed comparisons. They fix the fitted odds on three edges per tag, and the two-feature representation determines how the scorer extrapolates to new answers.

The next chapter asks how a terminal score changes an early action. Start on a finite tree where the exact gradient can be calculated by summation. State the relationship to the full generator and handle stopping and time limits explicitly. The four-item menu in Chapter 3 conditions on only 4.96% of the original policy mass. Any comparison of KL penalties needs to specify which reference is used.

See the [book plan](BOOK_PLAN.md), [section register](book/saim/section_data/section_status.csv), [migration notes](docs/IMPORT.md) and [C005 review](reports/C005/README.md).
