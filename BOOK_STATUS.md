# Book status

**C027 · Candidate replay, failure analysis, paired evaluation and [online edition](https://solari.stat.berkeley.edu/PostTrainingFromScratch/)**

The [integration review](reports/C027/README.md) connects the [five proposed additions](reports/C026/README.md) to Chapters 9–12. The reader now replays saved lists and separates selection errors from process errors. The companion includes the paired bootstrap and optional run records. The publication checks trace the downloads and reader files back to their reviewed inputs.

The reading edition contains 438 PDF pages in the supplied SAIM Technical Book v1.2 format. The introduction and twelve chapters assume familiarity with probability, statistical inference and linear algebra. The [visual review](reports/C024/README.md) and [current page inventory](reports/C024/pages.csv) track the revised layout. The [browser review and page guide](reports/C016/README.md) gives one reproducible check and the exercise and solution pages for each chapter. The [editorial report](reports/C015/README.md) traces the calculations and figures.

| Area | Reviewed in this edition | Further work |
| --- | --- | --- |
| Manuscript | Preface, introduction, 72 sections, 286 figures, 22 numbered tables, 180 exercises with linked solutions and 64 references | Author approval and selection of supplementary appendices |
| Companion | All 72 section programs and transcripts, twelve offline experiments and twelve tensor checks | Other browser engines and physical devices |
| Sources | 46 files mapped and 936 indexed locations in the supplied final survey | Rights and permissions review remains open |
| Evidence | Reconstructed probabilities, optimizer comparisons, revision targets and paired evaluation | New tasks, human evaluation and measured production costs |

The [final proof](reports/C024/README.md) preserves the pagination and all 1,149 internal links. The [MkDocs reader](website/README.md) publishes the reviewed pages, a gallery, exercise and solution links, the 72 programs with transcripts, and twelve labs. The public [project](https://github.com/osolari/PostTrainingFromScratch) holds the source on `main` and the verified site on `gh-pages`. The [live review](reports/C025/README.md) covers 119 reading routes and 12 labs. The [Overleaf sync guide](docs/guides/overleaf_runbook.md) describes the separate manuscript mirror and how to update it.

The [prose review](reports/C023/README.md) covers all 72 sections and the eleven transitions between chapters. The revised text follows the two readers from the first gradient step to the final transfer test. It distinguishes restarts from continued training, identifies the sampling rule behind each comparison and keeps all page numbers unchanged.

The [code review](reports/C022/README.md) connects all [154 numbered listings](reports/C022/listings.csv) to the [72 programs](reports/C022/programs.csv) and [158 output excerpts](reports/C022/outputs.csv). Use `make replay` to rebuild the chain of checkpoints and studies using the two recorded Chapter 10 ballots. The revised code preserves every saved transcript and all 20 generated files.

The [figure and table review](reports/C021/README.md) covers all 308 numbered displays on 297 pages. It includes individual notes and a [searchable index](reports/C021/visuals.csv) with the page, source location and revision status of each item. Revisions to 110 figures and 14 tables preserve all page numbers. The experiment and recorded results are unchanged.

The [citation review](reports/C020/README.md) traces 187 citations at 177 locations to 64 works. The [citation index](reports/C020/citations.csv) links each use to its manuscript line, printed page and chapter notes. The [source register](reports/C020/sources.csv) identifies the editions used. The fourth reference page leaves all twelve chapters on their previous pages.

The [derivation review](reports/C019/README.md) covers all 72 sections and the introduction. The [result index](reports/C019/results.csv) locates 86 numbered equations, 13 propositions, three theorems and 237 unnumbered displays. Fifty new tests check the mathematical claims against independent calculations and the saved experiments.

The [exercise review](reports/C018/README.md) gives an independent result for every problem. Its [index](reports/C018/exercises.csv) lists the question and solution pages, link keys and which entries were revised. The review preserves all 12 sets and the existing pagination.

Each chapter’s 15 exercises are followed by three pages of unboxed solutions. Each question links to its answer and gives its printed page. Answer headings link back. All twelve labs passed live checks in an offscreen WebKit browser at six widths from 320 to 1280 pixels.

## How to follow the experiment

Start with [the methods map](book/saim/latex_book_skeleton/shared/figures/post-training-map.tex) on page vi. The [two-page guide](book/saim/latex_book_skeleton/chapters/00-experiment.tex) on pages xiv–xv shows when to restore the supervised policy and how to recover the four-reply reference. The four strings account for 4.96% of the child’s unrestricted probability. Conditioning on them changes the denominator throughout the middle chapters.

[Proposition 4.1](book/saim/latex_book_skeleton/chapters/ch04/sections/02-scores.tex) characterizes the reply distributions a finite bigram can represent for one reader. The [Chapter 6 lab](book/saim/ch06/coverage.html) marks the boundary while keeping every fitted vote probability fixed. The new [continuity tests](tests/test_chapter_continuity.py) reconstruct both sides of that boundary and trace the records between chapters.

Chapter 12 starts on printed page 368, PDF page 394. For the child, filtering beats direct RL by 4.76 percentage points on one draw and trails by 0.48 points when the original count scorer chooses from four. Figure 12.14 marks the opening probabilities of both methods across sixteen seeds. The [paired results](reports/C014/README.md) and [paper notes](reports/C014/SOURCES.md) give the underlying evidence.

The ice sentence occurs in the original counts and later in 343 Chapter 10 revision targets. Chapter 12 includes the example used to fit the topic coefficient in its four-request average. The experiment measures behavior on known material. It supplies no new human preference sample or broad transfer benchmark.

[Book plan](BOOK_PLAN.md) · [Section register](book/saim/section_data/section_status.csv) · [Source audit](docs/IMPORT.md) · [Reader guide](book/saim/README_COMPANION_CODE.md)
