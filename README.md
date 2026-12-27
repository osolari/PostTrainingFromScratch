# Post-Training from Scratch

*From Supervised Fine-Tuning to Reinforcement Learning and Self-Improving Language Models*

[Try the offline exercise](book/saim/ch01/sky.html) · [Read the chapter plan](BOOK_PLAN.md) · [Run the six programs](book/saim/README_COMPANION_CODE.md) · [Check the current edition](BOOK_STATUS.md)

A model reads two explanations of the blue sky. One uses everyday language. The other introduces Rayleigh scattering. We show the model how to answer a child. How does this change the odds of each explanation for a physics student?

The [technical introduction](book/saim/latex_book_skeleton/chapters/00-introduction.tex) and [Chapter 1](book/saim/latex_book_skeleton/chapters/ch01/chapter.tex) develop this question from the supplied survey. The edition uses SAIM Technical Book v1.2 and follows the cumulative structure of *MoE Models from Scratch*. The [method map](book/saim/latex_book_skeleton/shared/figures/post-training-map.tex) connects feedback sources, data, objectives and sampling. The [twelve-chapter plan](BOOK_PLAN.md) covers the remaining development.

## Try the experiment

Open `book/saim/ch01/sky.html` in a browser. At learning rate 1, switch from **Child** to **Both**. Look for the sign change in the student's column. Each setting starts from the same three sentences.

The experiment uses 15 words, one stop token and 288 numbers. It fits a conditional bigram language model by counting and then updates its weights by gradient descent. The audience is an explicit input. The exercise measures a model's sensitivity to that input on familiar sentences. Learning to interpret new natural-language prompts remains a separate question.

To run the whole experiment in Python 3.10 or later, use the following command from this directory. It needs no third-party packages, network, GPU or stored model.

```bash
python3 book/saim/ch01/01_main-chapter-code/step_06_update.py
```

| One gradient step from the same base | Child margin | Student margin |
| --- | ---: | ---: |
| No demonstration | 0.0000 | 0.0000 |
| Child only | +3.8283 | +2.0194 |
| Both audiences | +0.9278 | −0.9278 |

Each margin is the log probability of the plain sentence minus that of the technical one, in nats. Its sign tells us which complete sentence is more probable. The [last transcript](book/saim/reference/ch01/step_06_update.txt) includes the unrelated ice sentence and three additional controls. Figure 1.6 plots the last four rows. Each plotted point starts again from the original counts.

## Reproduce the edition

| Command | Result |
| --- | --- |
| `make chapter` | Run each of the six steps and compare its transcript. |
| `make sources` | Verify the three preserved archives. Expand the selected survey and the prior PTFS project separately. |
| `make check` | Check transcripts, source files, import coverage, mathematical results, listing copies, exercise links and template identity. |
| `make companion` | Build and test a standalone `Chapter-1-Tiny-Lab.zip` under `output/sources/`. |
| `make book` | Compile `output/pdf/Post-Training-from-Scratch.pdf`. |
| `make overleaf` | Build `output/sources/Post-Training-from-Scratch-Overleaf.zip` and compile a fresh local extraction. |
| `make map` | Compile the standalone one-page method map from its own editable source ZIP. |
| `make survey-figure` | Create a separate survey source ZIP with revised Figure 1 and introductory discussion. |
| `make verify` | Run the tests, build the book and map, and package both source projects, the lab and the revised survey. |

The PDF and Overleaf commands use TeX Live with pdfLaTeX, BibTeX and latexmk. Select pdfLaTeX and the root `main.tex` in Overleaf. An untracked `.local.mk` can set a local TeX path. Use `make PYTHON=python3.12 verify` to select another Python interpreter.

Two independent checks are optional. Run `node tests/test_sky.js` to compare every browser setting with Python. With PyTorch installed, run `python3 book/saim/ch01/check_with_torch.py` to check all derivatives against automatic differentiation.

## Editorial sources

- The [manuscript inventory](history/README.md) identifies the original survey ZIP and the selected `CLAUDE_BASED_FINAL` directory.
- The [migration notes](docs/IMPORT.md), [file map](docs/import-map.csv) and [line-level survey index](docs/survey-index.csv) connect source material to chapters and record outstanding checks.
- The [section register](book/saim/section_data/section_status.csv) tracks 72 reader tasks. The [chapter guide](book/saim/latex_book_skeleton/authoring/CHAPTER_PRODUCTION_BLUEPRINT.md) defines the writing and numerical review sequence.
- The [current report](reports/C003/README.md) records the mathematical review, the corrections to the survey map and the scope of the checks. Previous reports and the PTFS snapshot remain available.
