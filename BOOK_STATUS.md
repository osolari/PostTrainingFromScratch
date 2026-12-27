# Book status

**C013 · Building a complete post-training pipeline · Local draft**

The 395-page reading edition uses the supplied final survey and SAIM Technical Book v1.2. The introduction and first eleven chapters assume familiarity with probability, statistical inference and linear algebra. The original source archives are unchanged.

| Area | Ready | Remaining |
| --- | --- | --- |
| Manuscript | Preface, introduction, Chapters 1–11, 249 figures, 20 tables, 165 linked solutions and 52 references | Chapter 12 and remaining appendices |
| Companion | 66 standard-library programs and transcripts, eleven offline labs, eleven optional tensor checks, saved inputs, student traces and a resumable checkpoint | Six section tasks |
| Scientific source | 46 files mapped and 936 source locations indexed in the selected survey | Remaining adaptation and figure provenance |
| Evidence | Replayed AI feedback, filtered self-training, two distillation objectives, mixed training, paired student comparisons | Independent evaluation, transfer and new human judgments |
| Review | Reading PDF, Overleaf archive, cumulative lab, methods map and separate survey with revised Figure 1 | Author review and subsequent editions |

## What changed in Chapter 11?

[Chapter 11](book/saim/latex_book_skeleton/chapters/ch11/chapter.tex) opens on printed page 301, PDF page 326. It starts with eight correct answers from Chapter 10’s revised policy after selection. The first update on those answers makes the student more likely to repeat “Air”. It can learn the first word while the conditional distribution of the second stays fixed. The [lab](book/saim/ch11/pipeline.html) lets readers release that restriction, change the teacher’s temperature, keep fewer probabilities and compare one student draw with a search.

The [four-student study](book/saim/reference/ch11/students.csv) starts every run at the same revised parent. Over 16 paired seeds and four updates the filter yields a mean pass rate of 84.37% versus 79.61% for direct RL. Hard and soft imitation give 77.31% and 77.29%. The scope is one question and four stopped replies. A [second experiment](book/saim/reference/ch11/mixed.csv) asks which improvements survive when supervised learning starts over from earlier weights. The [review](reports/C013/README.md) gives the independent checks, costs and limitations. The [paper audit](reports/C013/SOURCES.md) traces the production recipes.

## The starting point for Chapter 12

Keep the round-two checkpoint, ordered draws and winner positions alongside the unrounded inputs. Use the older verifier and recorded ballots to distinguish what was optimized from what can be measured independently. Compare the cost of repeated sampling to a single deployment draw. Investigate what evidence would justify transfer to new questions.

See the [plan](BOOK_PLAN.md), [section register](book/saim/section_data/section_status.csv), [migration notes](docs/IMPORT.md) and [companion guide](book/saim/README_COMPANION_CODE.md).
