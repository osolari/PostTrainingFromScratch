# C001 · First local review

Historical record at `eaa53d7`. [C002](../C002/README.md) replaces this chapter and the earlier import plan. The links below describe the repository at C001.

**Question for review.** Does the sorting example make the difference between feedback and a parameter update clear enough to carry into a token model?

## What changed

The [source record](../../history/README.md) preserves the earlier PTFS project and the supplied template. The [import decisions](../../docs/IMPORT.md) explain which claims and components still need validation. The active text uses the SAIM book renderer, metadata registry, colors, typography, logos and components unchanged. The author and affiliation follow the supplied people file.

The pilot recovers the sorting task from old Chapter 23. It adds a strict caller, three training records, a finite policy with analytic derivatives and a controlled change of target. The four strings were written by hand. There was no language model training run or external evaluator.

## Checks

| Check | Evidence |
| --- | --- |
| `make sources` | Verified the two archive digests and expanded 282 tracked PTFS files. The import map covers all 42 files in the five selected source directories. |
| `make check` | Six reader programs matched six transcripts, 12 listing and transcript copies matched, and 11 tests passed. Tests include malformed JSON, the three exercise answers, central differences and source identity. |
| `make book` | TeX Live 2024, pdfLaTeX and BibTeX produced 12 A4 pages. The final log has no unresolved references, warnings or overfull or underfull boxes. |
| `make overleaf` | Built the manuscript again from a fresh local extraction with the entrypoint at the root. The original draft, build cache and editorial files stay out of the bundle. |
| PDF inspection | Reviewed the rendered pages, verified navigation to all three solutions and back, and checked embedded fonts. |

A fresh checkout passed the reader tests and both builds with Python 3.12. The working directory also passed with Python 3.15.

The original verifier labels two responses exact. The caller accepts only one. The gradient calculation yields success probabilities of $e/(e+3)$ and $1/(e+3)$ after one step. The updated loss in both cases is $\log(e+3)-1$. The reviewed [transcripts](../../book/saim/reference/ch01) record the displayed values.

To regenerate the deliverables, run `make verify` from the root. Open `output/pdf/Post-Training-from-Scratch.pdf` or inspect `output/sources/Post-Training-from-Scratch-Overleaf.zip`. No upload is part of these commands.

## Open work

- The [plan](../../BOOK_PLAN.md) proposes twelve chapters. Only the pilot is in the reading edition.
- The earlier May report was described in project history. Its separate source ZIP was unavailable. The July PTFS checkout supplied the import baseline.
- The pilot checks four constructed replies. Chapter 2 must define how the evaluator generalizes to generated tasks and novel templates. Chapter 3 must establish actual CPU training cost and checkpoint reproducibility.
