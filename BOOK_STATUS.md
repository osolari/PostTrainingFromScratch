# Book status

**C012 · AI feedback, Constitutional AI and self-play · Local draft**

The 357-page reading edition uses the supplied final survey and SAIM Technical Book v1.2. The introduction and first ten chapters assume familiarity with probability, statistical inference and linear algebra. The source archives are unchanged.

| Area | Ready | Remaining |
| --- | --- | --- |
| Manuscript | Preface, introduction, Chapters 1–10, 218 figures, 18 tables, 150 linked solutions and 47 references | Chapters 11–12 and remaining appendices |
| Companion | 60 standard-library programs and transcripts, ten offline labs, ten optional tensor checks, saved policies, reward model, exact values, candidate lists and two AI responses | 12 section tasks |
| Scientific source | 46 files mapped and 936 source locations indexed in the selected survey | Adapt remaining material and check figure provenance |
| Evidence | Supervised revision, reversed AI judgments, reward fitting and direct preference learning, self-reward, SPIN and separate audits | Pipeline comparisons, transfer and new human judgments |
| Review | Reading PDF, Overleaf archive, cumulative lab, method map and separate survey with revised Figure 1 | Author review and subsequent editions |

## What changed in Chapter 10?

[Chapter 10](book/saim/latex_book_skeleton/chapters/ch10/chapter.tex) opens on printed page 266, PDF page 290. Chapter 9’s SFT list at seed 1, trial 36 starts with a correct sentence and a bad count, followed by a repeated word with a correct count. Two [recorded AI responses](book/saim/reference/ch10/judges.json) prefer the first sentence in either presentation order. The [offline lab](book/saim/ch10/judge.html) lets readers change the order, vary a constructed position bias and follow three four-round updates. The [chapter review](reports/C012/README.md) describes what the judges saw, which records trained the model and what was held out.

The supervised step uses 2,048 drafts, including 35 echoes. A single recorded edit removes the duplicated word. The preference stage uses 627 occurrences of six distinct comparisons. On the revised four-reply menu, a Bradley–Terry reward followed by exact KL-regularized control and a direct policy fit both assign 85.53% to the demonstration. The [selection audit](book/saim/reference/ch10/audit.csv) uses different lists from the same prompt. The [round comparison](book/saim/reference/ch10/rounds.csv) starts again from the original SFT menu. It shows how a constructed judge can become more confident while the policy loses diversity and fails the fixed word check.

## The starting point for Chapter 11

Keep the saved candidates and original indices, selection records, revisions, scores and independent checks. Trace which weights a student inherits and which data it receives. Compare fitting selected replies with using teacher probabilities or an online reward. Track collection, judgment and training costs separately. Measure what the student can do in one unaided draw.

See the [plan](BOOK_PLAN.md), [section register](book/saim/section_data/section_status.csv), [migration notes](docs/IMPORT.md), [C012 review](reports/C012/README.md) and [paper checks](reports/C012/SOURCES.md).
