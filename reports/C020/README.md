# C020 · References and evidence across the book

The preface, introduction and twelve chapters contain **177 citation sites**. Some name more than one work. The resulting **187 citations** lead to **64 entries** on printed pages 409–412. The additional bibliography page brings the reading edition to 438 PDF pages. Chapter, exercise and solution page numbers are unchanged.

## How to check a claim

Find the printed page in the [citation index](citations.csv). Each row gives the PDF page, reference number, citation key, manuscript file, line and review note. The [source register](sources.csv) lists each work once with its edition, author credit, destination and use count. The notes below connect the claims to specific sections, equations, tables and figures. A blank locator in the index means that the citation in the book gives only the reference number. The notes often give a more precise location.

For example, [LoRA Table 5](https://arxiv.org/pdf/2106.09685v2#page=10) holds the parameter budget approximately fixed as the number of adapted projections increases. With four projections the reported rank is two. Holding rank at eight would quadruple the count. Chapter 2 now labels that second calculation as a hypothetical design. In [DPO Table 2](https://arxiv.org/pdf/2305.18290v3#page=10), the column heading can suggest 272 people. [Appendix D.3](https://arxiv.org/pdf/2305.18290v3#page=27) describes 25 volunteers and 275 ratings before removing ties. Chapters 6 and 12 distinguish judgments from raters.

| Notes | Citations | What the evidence establishes |
| --- | ---: | --- |
| [Preface and introduction](intro.md) | 32 | Origins of the running examples, training procedures, the common opponent in InstructGPT and the sampling budgets for R1-Zero |
| [1 · Changing behavior](ch01.md) | 4 | The physics of the sky example, assumed reward scores and the choice model |
| [2 · Supervised fine-tuning](ch02.md) | 7 | Adapter ranks, quantization overhead, prompt selection and the scale of the LIMA ablation |
| [3 · Reward models](ch03.md) | 8 | Existence of a finite fit, ranking assumptions, numbers of prompts and comparisons, and the best-of-N bound |
| [4 · Terminal credit](ch04.md) | 11 | Which assumptions support each baseline, the return estimator and the optimal policy |
| [5 · PPO](ch05.md) | 11 | Reference penalties, the clipping argument, the training mixture and units for the eight published table values |
| [6 · DPO](ch06.md) | 16 | The preference objectives, the IPO target, opponent policies, sampling temperatures and human judgments |
| [7 · RLOO and GRPO](ch07.md) | 12 | The leave-one-out correction, normalization conventions and the survey's illustrative arithmetic |
| [8 · Verifiable rewards](ch08.md) | 10 | Verifier rules, the quadratic example, format rewards and distinctions among published RLVR recipes |
| [9 · Process supervision and search](ch09.md) | 17 | Label construction, solution scoring, search budgets and the difference between selecting a response and pooling answers |
| [10 · AI feedback and self-play](ch10.md) | 19 | Who supplied the feedback, how answers were ordered and what opponent each judge saw |
| [11 · Training pipelines](ch11.md) | 22 | Teacher and student checkpoints, generation and filtering stages, and the evidence available for each distillation objective |
| [12 · Evaluation](ch12.md) | 18 | Paired uncertainty, denominators, judge agreement, optimization pressure and pass-at-k estimates |

## Editions and attribution

Eight records join the original 56. Two identify the author's earlier book and supplied survey. The other six credit Strutt on scattering, Hunter on finite estimates, Luce on choice probabilities, Lambert and colleagues on RLVR, Hoeffding on concentration and Student on small-sample inference. The [bibliography](../../book/saim/latex_book_skeleton/shared/bibliography/references.bib) supplies 63 external links. The remaining work is the [unpublished survey](../../history/README.md), cited by appendix and identified as undated.

- Checked titles, bylines, years, venues and available volume, issue and page information against the papers and publication records. The printed bylines of [TRPO](https://proceedings.mlr.press/v37/schulman15.pdf) and [IPO](https://proceedings.mlr.press/v238/gheshlaghi-azar24a/gheshlaghi-azar24a.pdf) govern where the publisher's exported author order differs. Long teams may appear in abbreviated form. Collective bylines follow the source.
- All 41 arXiv destinations specify the version reviewed. For standalone preprints the year records the first posting. Where a later revision crosses a calendar year, the entry also identifies the revision. A conference citation retains its publication year even when the accessible copy is on arXiv.
- The [1959 Wiley record](https://books.google.com/books?id=c519AAAAMAAJ) confirms Luce's book. The original page 23 was unavailable for direct inspection. [Luce's 2008 article, Equation 4](https://scholarpedia.org/article/Luce%27s_choice_axiom) restates the formula and identifies that page and theorem. Chapter 3 cites both works. For Kool and colleagues, the [indexed paper text, Appendix B](https://openreview.net/pdf?id=r1lgTGL5DE#page=10) and [authors' poster](https://wouterkool.github.io/pdf/poster-buy-4-samples-free-baseline.pdf) agree on the correction.
- The published results were checked against their reports, including comparison conditions and units. The external models were never retrained for this review. The book's constructed examples and [recorded tiny runs](../../book/saim/reference) have separate evidence. The [derivations](../C019/README.md) and [worked problems](../C018/README.md) document the independent calculations.

## Verification

All 332 tests passed. The 72 section programs matched their transcripts, the labs passed their checks and both the companion and Overleaf archives passed clean builds. The [page inventory](pages.csv) records 438 pages and 1,145 internal links. The citation check reconciled the active manuscript with the compiled citation order, the destination of every citation and the URL printed with each linked entry. This checks the PDF's targets. Website availability can change.

Run from the repository root. The last two Python commands require PyMuPDF. The indexer refreshes both CSV indexes for this edition.

```sh
make sources
make verify
make check-labs
python3 reports/C020/index_sources.py
python3 reports/C017/check_pages.py > build/pages-current.csv
diff reports/C020/pages.csv build/pages-current.csv
```

The [offline tests](../../tests/test_references.py) catch unknown or unused keys, missing or duplicated URLs, unversioned arXiv links and incorrectly parsed groups. The [indexer](index_sources.py) also checks that every cited work appears in the corresponding chapter note. Assessing the meaning of a claim still requires reading the cited passage.
