# Book status

**C004 · Supervised fine-tuning from scratch · Local draft**

The reading edition uses the supplied final survey and the original SAIM Technical Book v1.2 design. The preface, introduction and first two chapters assume fluency in probability, statistical inference and linear algebra. The original archives remain intact.

| Area | Ready | Remaining |
| --- | --- | --- |
| Manuscript | Preface, technical introduction, Chapters 1–2, 23 figures, 5 tables, 30 linked solutions and 26 references | Chapters 3–12 and remaining appendices |
| Companion | Twelve standard-library programs with transcripts, two offline exercises, two optional tensor checks and a reproducible supervised checkpoint | 60 section tasks |
| Scientific source | 46 files mapped, 936 source locations indexed in the selected survey edition | Adapt each remaining item alongside its chapter and check figure provenance |
| Evidence | Three sentences, two audience tags, exact slopes, masked targets, training and replay, rank-one updates and matched data schedules | Transfer to new questions, preference learning and downstream experiments |
| Review | PDF, Overleaf source, cumulative lab, standalone method map and separate survey source with revised Figure 1 | Author review and subsequent editions |

## The starting point for Chapter 3

Use the [four-step supervised policy](book/saim/reference/ch02/sft_parent.json) from the balanced demonstrations. It favors the plain sky response for a child and the technical one for a student. The two responses are familiar from pretraining. Ice is excluded only from supervised training. Its likelihood measures retention on one sentence.

Chapter 3 follows survey §§2–3, 5 and 8 and Appendices E.3 and F. Keep the policy fixed while constructing preference pairs. Distinguish the log probability of generating a reply, a learned score for that reply and the chance that a teacher will prefer it. Start with the survey's illustrative 1.6 score difference, then check the consequences of drawing several candidates and selecting the best.

See the [book plan](BOOK_PLAN.md), [section register](book/saim/section_data/section_status.csv), [migration notes](docs/IMPORT.md) and [C004 review](reports/C004/README.md).
