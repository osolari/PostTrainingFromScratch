# C021 · Figures and tables

The review covers **286 numbered figures and 22 numbered tables** on 297 pages, including the seven introductory figures. Every item has a row below in its chapter notes. **110 figures and 14 tables changed**, counting edits to drawings, labels, captions, visual-index entries and table cells. Some revisions improve how to read a correct result. The experiment, checkpoints and measured results are unchanged.

The [visual index](visuals.csv) gives the printed page, PDF page, title, label, source file and line, surrounding section, review file and revision status. The individual notes record the calculation or evidence and what the display should convey. The [page inventory](../C020/pages.csv) is identical after rebuilding. All 308 visual index links still reach the intended captions.

## Reading the revisions

| Review | Figures | Tables | Revised figures | Revised tables | Example |
| --- | ---: | ---: | ---: | ---: | --- |
| [Introduction](intro.md) | 7 | 0 | 5 | 0 | I.1 follows four paths from scored samples. I.7 keeps each reply's color as the denominator changes. |
| [1 · Counting and scores](ch01.md) | 6 | 3 | 4 | 1 | Table 1.3 points to the directional derivative. Figure 1.6 identifies the four independent learning rates. |
| [2 · Supervised fine-tuning](ch02.md) | 12 | 2 | 7 | 1 | Figures 2.1–2.6 distinguish a genuine stop, missing text, a shifted label and a masked slot. |
| [3 · Reward models](ch03.md) | 18 | 2 | 12 | 1 | Figure 3.13 uses full-precision bar boundaries. Figure 3.14 marks the five-draw optimum on both panels. |
| [4 · Terminal credit](ch04.md) | 18 | 1 | 10 | 0 | Figure 4.13 separates conditioning cost from the cost of selection and shows both in nats. |
| [5 · PPO](ch05.md) | 20 | 2 | 12 | 1 | Figure 5.4 distinguishes the last reward of a complete reply from the value estimate on a cut path. |
| [6 · Direct preference optimization](ch06.md) | 25 | 2 | 7 | 2 | Figure 6.12 shows where the fixed reference enters the policy and the preference margin. |
| [7 · RLOO and GRPO](ch07.md) | 27 | 2 | 9 | 1 | The covariance argument after Figure 7.10 counts identical and reversed index pairs separately from the vanishing case. |
| [8 · Verifiable rewards](ch08.md) | 27 | 1 | 7 | 0 | Figure 8.21 includes all five runs. The two panels of Figure 8.22 share a percentage scale. |
| [9 · Process supervision and search](ch09.md) | 28 | 1 | 10 | 1 | Figure 9.23 separates word accuracy from validity of the whole play. Table 9.1 specifies percentages. |
| [10 · AI feedback](ch10.md) | 32 | 2 | 8 | 2 | Figure 10.5 includes the sixth prediction, the stop. Figure 10.14 distinguishes smoothed pair odds from consistent path odds. |
| [11 · Training pipelines](ch11.md) | 31 | 2 | 8 | 2 | Figure 11.8 now labels the branches conditional on the sampled reply. |
| [12 · Evaluation](ch12.md) | 35 | 2 | 11 | 2 | Figure 12.20 separates equality of costs from the first whole request count that makes fitting cheaper. |
| **Total** | **286** | **22** | **110** | **14** | |

### Three checks worth repeating

1. **Figure 3.13, p. 71.** On the four-reply menu, count selection returns M with probability (1−q_D)ᴺ − (q_O+q_I)ᴺ. At N = 16 this is 0.75626215. The old printed number was correct, but exponentiating rounded inputs in the drawing gave a width rounding to 75.62%. The rebuilt bar widths give 53.49%, 89.84%, 75.63% and 32.71%, agreeing with all four labels. See the [selection run](../../book/saim/reference/ch03/step_06_select.txt).
2. **Figure 8.21, p. 242.** Under the strict rule only M passes. The loose rule passes M and D. The red part of each stack must therefore have width p_D on a zero-based scale. In the previously omitted length-only arm, 52.75% true passes plus about 0.95% false positives give 53.70% accepted. Each estimate averages 16 runs of 512 draws. See the [run records](../../book/saim/reference/ch08/swap.csv).
3. **Figure 11.8, p. 338.** Given Y = i the keep probability is aᵢ. The overall acceptance rate A(p) averages aᵢ against the generating law p. Labeling the branches with that average after revealing Y would erase the very dependence that makes filtering useful. When A(p) is positive the resulting target probability is pᵢ aᵢ / A(p). See [the derivation](../C019/ch11.md).

## Evidence and verification

- Inspected the typeset diagrams and tables beside the surrounding text, tracing arrows, units, denominators, scales, group sizes, missing outcomes and tie rules. Compared the revisions with the previous edition, C020. A schematic arrow or box size represents a magnitude only where the figure gives it that meaning.
- The [mathematical review](../C019/README.md) supplies independent derivations. Measured points were checked against the [archived experiments](../../book/saim/reference) and numerical reconstructions. Published comparisons use the original studies and the [edition-specific source notes](../C020/README.md). No external models were retrained.
- Added 26 tests covering the [introductory charts and Chapters 1–3](../../tests/test_visuals_123.py), [4–6](../../tests/test_visuals_456.py), [7–9](../../tests/test_visuals_789.py), [10–12](../../tests/test_visuals_101112.py) and [complete inventory](../../tests/test_visual_inventory.py). Extended the [verifier plots test](../../tests/test_rlvr_plots.py) to the fifth run. All 358 tests and the lab checks passed. The 72 programs reproduced the saved transcripts. The Overleaf and companion archives passed fresh builds.
- The book has 438 pages and 1,145 internal links. The [PDF check](../C017/check_pages.py) confirmed the indices, exercise links, page boundaries and labels. The [citation check](../C020/index_sources.py) matched the 187 citation links to 64 works. Two source line numbers moved by one line in Chapter 7.

## Offline viewer

Open `output/Figures-and-Tables.html` in a browser. Search by number or topic, choose a chapter or show only revised entries. Select a graphic to enlarge it. **View previous** switches to the corresponding C020 crop where available. Review notes always describe the current edition. The viewer passed offline WebKit checks at widths of 320, 360, 390, 768, 1024 and 1280 pixels.

To regenerate the current edition from a fresh repository, run the commands below. The last three Python commands require PyMuPDF. To include both sets of images, append `--previous path/to/C020.pdf` to the gallery command with the original C020 reading edition saved separately. The two-edition viewer embeds all 432 images and needs no other files to open.

```sh
make sources
make verify
make check-labs
python3 reports/C017/check_pages.py > build/pages-current.csv
diff reports/C020/pages.csv build/pages-current.csv
python3 reports/C021/index_visuals.py
python3 reports/C021/gallery.py
```
