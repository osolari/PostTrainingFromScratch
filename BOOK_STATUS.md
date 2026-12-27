# Book status

**C014 · What actually improves a language model? · Full twelve-chapter draft**

The reading edition contains 437 PDF pages in the supplied SAIM Technical Book v1.2 format. The introduction and all twelve chapters assume familiarity with probability, statistical inference and linear algebra. The original survey and template archives are unchanged.

| Area | Ready | Further review |
| --- | --- | --- |
| Manuscript | Preface, introduction, Chapters 1–12, 284 figures, 22 tables, 180 exercises with linked answers and 56 references | Author review, cross-chapter terminology and remaining appendix decisions |
| Companion | All 72 section programs, reviewed transcripts, twelve offline experiments and twelve optional tensor checks | Platform and browser checks beyond the local environment |
| Sources | 46 files mapped and 936 indexed locations in the supplied final survey | Bibliographic and rights review before publication |
| Evidence | Replayed pipeline, independent word check, paired estimates, controlled transfer and explicit serving budgets | New tasks, human evaluation and measured production costs |

## What changed in Chapter 12?

[Chapter 12](book/saim/latex_book_skeleton/chapters/ch12/chapter.tex) starts on printed page 335, PDF page 361. One draw favors Chapter 11’s filtered student over direct RL by 4.76 percentage points. Four tries and the Chapter 3 count selector put it 0.48 points behind. The [fresh lists](book/saim/reference/ch12/outcomes.csv) distinguish missed opportunities from missing answers. The [offline experiment](book/saim/ch12/evidence.html) lets readers change the selector, budget and sharing of the first-word update.

The child’s sky score alone cannot say what the physics student will receive. Two implementations that agree on every child probability change the equally weighted two-reader result by −1.60 and +14.11 percentage points. The [final comparison](book/saim/reference/ch12/summary.csv) adds a second question. Without a topic cue the model sees the same inputs for sky and ice. A supplied cue and one learned coefficient let the same student respond differently. The four-cell average includes the fitting example.

The [review](reports/C014/README.md) documents numerical and production checks. The [paper notes](reports/C014/SOURCES.md) preserve the versions, judges, denominators and axes of the external comparisons.

## Scope of this edition

All six tasks for each of the twelve chapters are drafted. The tiny experiment traces changes on known material. It supplies no new human preference sample or broad transfer benchmark. The next editorial pass can focus on the full reading sequence, the companion on additional platforms and the selection of supplementary material from the survey.

[Book plan](BOOK_PLAN.md) · [Section register](book/saim/section_data/section_status.csv) · [Source audit](docs/IMPORT.md) · [Reader guide](book/saim/README_COMPANION_CODE.md)
