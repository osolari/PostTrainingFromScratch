# C017 · Visual review of the reading edition

The review covered all 439 pages of the incoming PDF, from the cover to the last reference. The revised edition has 437 pages. Two pairs of short figure lists now share pages. The introduction retains its Roman numerals, and the chapters and references retain printed pages 1–411. Add 26 to an Arabic page number in a viewer that counts the cover as page 1.

The [page inventory](pages.csv) identifies every revised page by its PDF position, printed number and section. It lists numbered figures, tables, equations, listings, exercises and solutions on the page. Unnumbered displays, inline mathematics and raw program output were part of the visual review. They do not receive separate numbers in the inventory.

## Changes by location

| Printed pages | What changed |
| --- | --- |
| Cover and i–xxv | Rebalanced the contents across three pages. Placed the ice probability inside its bar in Figure I.7. Grouped Chapters 3 and 4, then 5 and 6, in the figure index. |
| 1–23 | Aligned the headings in Tables 1.1 and 1.2. Gave the five questions and five answers on each practice page consistent link positions throughout the book. |
| 24–52 | Aligned the field descriptions in Table 2.1 and kept short caption endings together. |
| 53–84 | Moved both score annotations in Figure 3.8 clear of the guides. Kept the dashed interval boundaries clear of the labels in Figure 3.15. |
| 85–114 | Adjusted connectors and the credit weights in Figures 4.1 and 4.12. Reflowed short endings in the proof and the worked solutions. |
| 115–147 | Adjusted the rollout schematic and kept short captions and mathematical symbols together. Clarified the sign of the repeat coordinate on page 132. |
| 148–183 | Separated the factors and labels under Equation 6.7. Clarified where the additive constant is fixed on page 151. Adjusted chart labels and guides, including Figure 6.6. |
| 184–218 | Increased contrast on tree branches and group comparisons. Gave the replay identities in Solution 7.13 separate display lines. |
| 219–254 | Set three verifier outputs in aligned columns. Spaced the zero and right limit in Figure 8.9. Kept the Gibbs multiplier in Solution 8.10 intact. |
| 255–292 | Aligned the trace and tree outputs. Moved tick labels away from the endpoints in Figure 9.20. Broke long Python lines at spaces and explained the column order on page 283. |
| 293–330 | Separated the legend from observations in Figure 10.16. Kept the final parenthesis with its expression in Listing 10.14 and made the command continuation explicit on page 324. |
| 331–367 | Directed the arrow in Figure 11.7 to the ceiling. Displayed the teacher, winner and temperature formulas and aligned the two gradient estimates in Solution 11.5. |
| 368–408 | Repositioned labels on the evaluation curves, adjusted code continuations and set the softmax comparison as a display. |
| 409–411 | Kept each bibliographic entry on a single page. References 15 and 37 now begin at the tops of pages 410 and 411. |

## Evidence

The original and revised pages were rendered with Poppler, reviewed in page order by chapter and checked at higher magnification where labels or lines were close. After further edits we compared rendered pages, inspected changed regions and checked the final proof. This was a digital review of the A4 pages. Paper, binding and printer behavior were outside its scope.

- The figure and table index links to all 286 figures and 22 numbered tables. The printed labels of 86 numbered equations and 154 numbered program listings agree with their page destinations.
- Each of 180 exercises displays the answer page. Each unboxed answer links back to the question. All 360 links land on their matching destinations. Each answer is three printed pages after its question in this edition.
- All 1,099 internal PDF links resolve. The reader build and a fresh extraction of the Overleaf source compile without missing glyphs, box warnings or unresolved references.
- The 249 reader tests include a check of all 30 data rows in the five typeset outputs against the [publication copies](../../book/saim/latex_book_skeleton/shared/code). All 72 section runs match their reference transcripts. Training code, checkpoints, the original verifier and the SAIM style files are unchanged.

Run the following commands at the repository root to repeat the build and inventory. The inventory uses PyMuPDF and the auxiliary file from the same build. It checks page numbers, text bounds, labels and destinations. Plot contrast, clearances, wrapping and spacing still require looking at the rendered pages.

```sh
make verify
python3 reports/C017/check_pages.py > build/checked-pages.csv
diff reports/C017/pages.csv build/checked-pages.csv
```
