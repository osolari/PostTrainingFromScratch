# Final proof and web edition

The [page register](pages.csv) contains one inspection note for each of the 438 physical pages. Filter **Prose edit in C023** for the 265 pages affected by the earlier edit. Filter **Layout edit in C024** for the pages where this proof changed the rendered image. The first page of Chapter 1 is PDF page 27, printed page 1.

| Review notes | PDF pages | Reviewed | Earlier prose edit | Layout edit | Both |
| --- | --- | ---: | ---: | ---: | ---: |
| [Front matter and Chapters 1–4](first.md) | 1–140 | 140 | 79 | 22 | 12 |
| [Chapters 5–8](mid.md) | 141–280 | 140 | 94 | 24 | 15 |
| [Chapters 9–12 and bibliography](late.md) | 281–438 | 158 | 92 | 31 | 18 |
| Total | 1–438 | 438 | 265 | 77 | 45 |

## Reading the proof

We inspected the rendered pages in sequence and enlarged dense passages and suspect breaks. We checked page turns, heading placement, paragraph endings, equations, captions, code, exercise groups, solutions and the separation from running heads and footers. We kept space at the end of a self-contained example when moving the next heading would separate it from its diagram.

The adjustments keep expressions together, remove isolated last words and shorten crowded captions. For example, PDF page 31 keeps the stop marker with its index, page 130 keeps the price equality above the crossing plot, and page 242 keeps the signed advantage legible in Solution 7.2. Eight listing captions in Chapters 10–12 were shortened. The code and recorded results are unchanged.

We reviewed the affected regions after typesetting. Comparing the final proof with the incoming proof at 72 dpi gave 361 identical pages. All 1,012 LaTeX labels retained their page assignments. The outline and the ordered destinations of all 1,149 internal links were preserved. Each of the 180 exercises still links to its solution and back. The TeX build reported no overflow, missing characters or unresolved references.

## Reproduce the checks

Run `make verify replay check-labs` and then `python3 reports/C024/check.py` with PyMuPDF installed. The latter checks the current PDF, TeX labels, page bands, cross-references and inventory. It also accepts `--before-prose PATH --before-layout PATH` with proofs built from commits `afb9a69` and `87289c6`, respectively. Use the same TeX and font versions for visual comparisons. Text extraction marks the first set of changes and rendered pixels mark the second.

The book and companion passed the 397 tests, chapter replays, recorded output comparisons and fresh archive builds. The [online edition](https://solari.stat.berkeley.edu/PostTrainingFromScratch-reader/) uses the same proof. Its [build and test guide](../../website/README.md) describes the browser and publication checks. The reader and labs passed 114 WebKit runs across six widths. All 892 files in the deployed Git tree matched the verified copy. We also compared 46 HTTPS responses byte for byte, including a section from every chapter, all twelve labs and all three downloads.
