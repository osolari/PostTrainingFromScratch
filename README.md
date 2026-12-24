# Post-Training from Scratch

Train two copies of a model on two slightly different answers. Both reach the same training loss. One becomes more likely to return a usable answer, and the other becomes less likely. Chapter 1 lets you check every probability by hand and run the experiment in six short Python programs.

**[Read the full book plan](BOOK_PLAN.md)** · [Import map](docs/import-map.csv) · [Current status](BOOK_STATUS.md) · [Companion guide](book/saim/README_COMPANION_CODE.md)

This repository starts a twelve-chapter book on teaching language models with examples, preferences and rewards. It follows the chapter and companion structure of *MoE Models from Scratch* and uses the supplied SAIM Technical Book v1.2 template. C001 includes one pilot chapter. The [original PTFS draft and companion](history/README.md) are preserved for the remaining work.

## Run Chapter 1

From this directory, run the following command with Python 3.10 or newer. It needs no third-party packages, GPU, network or downloaded model.

```bash
python3 book/saim/tools/run_chapter.py 1 --check
```

Look at the last two rows. With A as the target, the probability of a usable reply rises from 0.2500 to 0.4754. With D as the target it falls to 0.1749. The loss is 0.7437 in both cases. These probabilities describe a four-choice teaching model on an authored example.

## Build or develop the book

| Command | What it does |
| --- | --- |
| `make check` | Run all six programs, compare transcripts and listing copies, and test calculations, solutions, design files and import coverage. |
| `make sources` | Verify both source archives and unpack a reading copy of PTFS at `build/sources/ptfs/`. |
| `make book` | Build `output/pdf/Post-Training-from-Scratch.pdf`. |
| `make overleaf` | Check the reader, package the manuscript, and compile a clean extraction of `output/sources/Post-Training-from-Scratch-Overleaf.zip` locally. |
| `make verify` | Run the complete set of checks and both PDF builds. |

The PDF commands require a full TeX Live installation with pdfLaTeX, BibTeX and latexmk on the path. This preview was tested with TeX Live 2024. Use `make PYTHON=python3.12 verify` to select a different Python. An optional untracked `.local.mk` can add a local TeX installation to `PATH`. The source ZIP has `main.tex` at its root. Select pdfLaTeX if using it in Overleaf. Outputs are generated locally.

## Find the right source

| Path | Role |
| --- | --- |
| [BOOK_PLAN.md](BOOK_PLAN.md) | Reading order, experiments, milestones and the Chapter 2 work list |
| [docs/IMPORT.md](docs/IMPORT.md) | Source audit, migration decisions, known bugs and planned figures |
| [book/saim/section_data](book/saim/section_data/section_status.csv) | Six reader tasks per chapter and current status |
| [book/saim/latex_book_skeleton](book/saim/latex_book_skeleton/main.tex) | The active manuscript, with [chapter guidance](book/saim/latex_book_skeleton/authoring/CHAPTER_PRODUCTION_BLUEPRINT.md) |
| [book/saim/ch01](book/saim/ch01/01_main-chapter-code) | The six editable Python programs |
| [reference](book/saim/reference/ch01) and [tools](book/saim/tools) | Reviewed output, chapter runner and listing synchronization |
| [src/ptfs](src/ptfs) | Imported PTFS records, task functions, verifier, original license and notice |
| [history](history/README.md) and [reports](reports/C001/README.md) | Frozen inputs and local review evidence |

The next milestone is [Chapter 2](BOOK_PLAN.md#start-c002-here). It builds the task generator, evaluation rules and data splits needed before training the first decoder.
