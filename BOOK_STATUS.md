# Book status

**C011 · Process supervision, search and inference-time compute · Local draft**

The 317-page reading edition uses the supplied final survey and SAIM Technical Book v1.2. The introduction and first nine chapters assume familiarity with probability, statistical inference and linear algebra. The source archives are unchanged.

| Area | Ready | Remaining |
| --- | --- | --- |
| Manuscript | Preface, introduction, Chapters 1–9, 186 figures, 16 tables, 135 linked solutions and 44 references | Chapters 10–12 and remaining appendices |
| Companion | 54 standard-library programs and transcripts, nine offline labs, nine optional tensor checks, saved policies, reward model, exact values and paired studies | 18 section tasks |
| Scientific source | 46 files mapped and 936 source locations indexed in the selected survey | Adapt remaining material and check figure provenance |
| Evidence | Verifier replay, step and continuation labels, exact search probabilities, matched attempts and cost limits | AI judgments, self-training, transfer and human judgments |
| Review | Reading PDF, Overleaf archive, cumulative lab, method map and separate survey with revised Figure 1 | Author review and subsequent editions |

## What changed in Chapter 9?

[Chapter 9](book/saim/latex_book_skeleton/chapters/ch09/chapter.tex) opens on printed page 231, PDF page 253. A player puts down “Air”, reports three cards left, then uses the remaining four correctly. Chapter 8’s verifier accepts the words. The [offline lab](book/saim/ch09/search.html) lets readers change the count, compare the minimum and product of the step scores, then vary the number of attempts. The [chapter review](reports/C011/README.md) traces the labels, costs, numerical checks and external results.

The [study](book/saim/reference/ch09/pools.csv) reuses the frozen SFT menu and two sets of Chapter 8 policies. On 2,048 SFT lists of four attempts, the strict verifier and the minimum step score each found all 1,949 available legal answers. Requiring every step to be correct gives 1,484 and 1,796 successes respectively. The strict verifier can inspect more candidates at the same cost limit. Figures 9.23–9.26 compare those decisions, a sampling reversal and the exact effect of additional attempts. All trials concern the same prompt and four replies. The added inventory note is a constructed observation independent of the words.

## The starting point for Chapter 10

Keep the candidates, independent checks and trial identities. Ask a model to judge a pair, switch the presentation order and map both choices back to the original replies. Separate the judge’s rubric and training labels from the independent audit. Track which checkpoint generated each reply and which supplied feedback.

See the [plan](BOOK_PLAN.md), [section register](book/saim/section_data/section_status.csv), [migration notes](docs/IMPORT.md) and [C011 review](reports/C011/README.md).
