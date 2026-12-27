# Book status

**C010 · Reinforcement learning with verifiable rewards · Local draft**

The 278-page reading edition uses the supplied final survey and SAIM Technical Book v1.2. The introduction and first eight chapters assume familiarity with probability, statistical inference and linear algebra. The source archives are unchanged.

| Area | Ready | Remaining |
| --- | --- | --- |
| Manuscript | Preface, introduction, Chapters 1–8, 158 figures, 15 tables, 120 linked solutions and 40 references | Chapters 9–12 and remaining appendices |
| Companion | 48 standard-library programs and transcripts, eight offline labs, eight optional tensor checks, saved policies, reward model, exact values and paired studies | 24 section tasks |
| Scientific source | 46 files mapped and 936 source locations indexed in the selected survey | Adapt remaining material and check figure provenance |
| Evidence | Chapter 7 GRPO replay, strict and loose verifiers, attempted rollout budgets, transfer probes and counterexamples | Process supervision, search, broader transfer and human judgments |
| Review | Reading PDF, Overleaf archive, cumulative lab, method map and separate survey with revised Figure 1 | Author review and subsequent editions |

## What changed in Chapter 8?

[Chapter 8](book/saim/latex_book_skeleton/chapters/ch08/chapter.tex) opens on printed page 198, PDF page 219. We keep the child sky prompt and the original four stopped paths. A constructed card task requires the five words of the demonstration exactly once, in any order. The [lab](book/saim/ch08/verifier.html) lets readers change a reply, remove its stop and regrade the same group. The [chapter review](reports/C010/README.md) connects the rule to the initial gradient and the measured trajectories.

The [study](book/saim/reference/ch08/swap.csv) reproduces Chapter 7’s learned-reward GRPO policy in every block. With a strict checker, the mean chance of a legal play after 512 attempts rises from 76.11% to 81.75% over 16 paired seeds. Mean repeats fall from 6.20% to 1.46%. Figures 8.19–8.23 show training progress, differences by seed, false positives and rollout costs. Correctness equals an ordered hit only on the menu, which accounts for 4.96% of the original SFT mass. All 120 permutations are legal outside the restriction. The rule cannot certify an explanation.

## The starting point for Chapter 9

Use the checked outcomes, logged reply costs and prefix tree to separate one-draw accuracy, selection among multiple draws and step-level credit. Keep the continuation policy explicit when estimating a prefix value. Charge every attempted completion to the budget, including rejected candidates.

See the [plan](BOOK_PLAN.md), [section register](book/saim/section_data/section_status.csv), [migration notes](docs/IMPORT.md) and [C010 review](reports/C010/README.md).
