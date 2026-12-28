# Live browser review and publication

[Read the book](https://solari.stat.berkeley.edu/PostTrainingFromScratch/) · [Live results by address and viewport](browser.csv) · [Rebuild the site](../../website/README.md) · [Sync Overleaf](../../docs/guides/overleaf_runbook.md)

The public [PostTrainingFromScratch repository](https://github.com/osolari/PostTrainingFromScratch) holds the manuscript and MkDocs source on `main`. Its `gh-pages` branch retains the original reader history and serves the website. The tested Pages commit is [508b085](https://github.com/osolari/PostTrainingFromScratch/commit/508b085c8ff8b476f37dffcfaab6b8a392d5b9e6).

## WebKit over HTTPS

The browser opened the published URLs directly. The sitemap contained the expected 119 reader pages. All 226 runs passed. The review covered 131 distinct HTML documents and saved 76 screenshots. Measurements refer to browser viewport widths in CSS pixels. These are offscreen WebKit sessions on macOS. Testing on physical phones and other browser engines remains open.

| Pages | Widths | Runs |
| --- | --- | ---: |
| 112 other reader routes | 1024 | 112 |
| Home, Section 1.1, Chapter 7 solutions, figures, lab directory, programs, downloads | 320, 360, 390, 768, 1024, 1280 | 42 |
| Twelve interactive labs | The same six widths | 72 |

Run `make check-reader-live` to repeat the HTTPS tests and `make check-reader-browser check-browser` to test the offline reader and labs. The [browser runner](../../tests/browser/live.py) records the URL, viewport, outcomes, JSON details, screenshots and batch logs under `build/browser/live/`.

## Defects reproduced and fixed

- Abbreviations could return individual programs or the introduction ahead of the relevant chapter. DPO, GRPO and RLVR now open the chapter overviews first. Exercises and the gallery rank ahead of duplicate printed headings. Results support arrow-key navigation.
- The first zoom step could take a 440-pixel page to 1,471 pixels. It now increases the fitted size by 25 percent and keeps the center in view. Long image titles wrap. Keyboard zoom and reset work.
- Gallery search now combines figure number and title words. Returning to the same figure after filtering to tables reveals it and clears incompatible filters.
- Cached home pages now refresh the saved reading position. Clearing the saved position hides the resume link.
- Chapter numbers stay together in the sidebar. Mobile filters and chapter shortcuts have larger tap targets. The search dialog has a single scrolling results region in landscape. Long code scrolls clear of the copy control.
- Exercise and solution tabs identify the chapter. The gallery and printed index have different titles. The book and its labs now have 131 distinct document titles.

## Content and downloads

The live check compared 891 served files with the release. The remaining file in the branch is the empty Pages marker. The reading sequence spans all 438 pages exactly once. All 1,149 internal and 89 outgoing PDF links kept their targets. The outgoing check covers destination addresses, not the availability of external papers. All 308 gallery images, 180 exercise pairs, 72 program transcripts and 12 labs matched their sources. A fresh extraction of the companion reproduced all 72 transcripts. The offline build verified 2,359 distinct local destinations.

## Overleaf

A fresh clone of the [project](https://www.overleaf.com/project/6a04db2a4beb0b0205ffa29d) at `b77da08` contained 583 book files matching the tested ZIP and 70 preceding survey files under `original-survey/`. The original survey tree matched the preceding Overleaf commit `426f9d8` exactly. Compiling the fresh checkout locally with pdfLaTeX and BibTeX reproduced the outline and rendered appearance of all 438 pages. The Overleaf web compiler was not exercised. The mirror and remote agreed, and both sync previews contained no file changes.
