# Book status

**C006 · Reinforcement learning for language models · Local draft**

The 131-page reading edition uses the supplied final survey and the original SAIM Technical Book v1.2 design. The preface, introduction and first four chapters assume fluency in probability, statistical inference and linear algebra. The original archives remain intact.

| Area | Ready | Remaining |
| --- | --- | --- |
| Manuscript | Preface, technical introduction, Chapters 1–4, 59 figures, 8 tables, 60 linked solutions and 33 references | Chapters 5–12 and remaining appendices |
| Companion | 24 standard-library programs and transcripts, four offline exercises, four optional tensor checks, two frozen models and one reference calculation | 48 section tasks |
| Scientific source | 46 files mapped and 936 source locations indexed in the selected survey edition | Adapt each remaining item alongside its chapter and check figure provenance |
| Evidence | Three sentences, two tags, masked training, rank-one adaptations, comparison fitting, exact selection laws, filtered updates, policy gradients and KL control | PPO, transfer and human judgments |
| Review | Reader PDF, Overleaf archive, cumulative lab, method map and separate survey with revised Figure 1 | Author review and subsequent editions |

## The starting point for Chapter 5

Keep the [four-step SFT policy](book/saim/reference/ch02/sft_parent.json) and the [fitted count head](book/saim/reference/ch03/reward.json) frozen. The [Chapter 4 paths](book/saim/reference/ch04/control.json) give exact regression targets for both tags. They describe the initial policy conditioned on four complete replies, with a separate analytical optimum at β = 1. They cover only 4.96% of the unrestricted policy per tag. The five-logit experiment leaves both original checkpoints unchanged.

For PPO, distinguish the current policy, rollout snapshot, reference, scorer and critic. Start on the same support. At initialization the ratios are one, the shaped payments reduce to the terminal score, and the exact first two advantages on M are +0.623399 and −0.056165. After a policy change, reevaluate the critic and account for each sampled log ratio including the stop. Treat transfer to unrestricted rollouts as a distinct experiment.

See the [book plan](BOOK_PLAN.md), [section register](book/saim/section_data/section_status.csv), [migration notes](docs/IMPORT.md) and [C006 review](reports/C006/README.md).
