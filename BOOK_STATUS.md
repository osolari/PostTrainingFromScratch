# Book status

**C002 · Introduction and Chapter 1 · Local draft**

The reading edition uses the supplied final survey and the original SAIM Technical Book v1.2 design. It replaces the C001 pilot. All source documents remain available.

| Area | Ready | Remaining |
| --- | --- | --- |
| Manuscript | Preface, technical introduction, visual index, Chapter 1, 15 exercises with solutions and references | Chapters 2–12 and remaining appendices |
| Companion | Six standard-library programs, reference transcripts, an offline interactive exercise and an optional PyTorch cross-check | 66 section tasks |
| Scientific source | 46 files mapped, 936 source locations indexed in the selected survey edition | Adapt each item alongside its chapter and check figure provenance |
| Evidence | Three-line pretraining corpus, two one-step runs, weight restoration and half-step controls | Held-out generalization, supervised parent checkpoint and downstream experiments |
| Review | Local PDF, clean Overleaf build and independently extracted exercise ZIP | Author review and subsequent editions |

The next chapter follows the survey's Section 4 and Appendix E.2. Carry forward the tested sequence likelihood and first reproduce the six targets in a masked batch. Extend the example to role markers, unequal lengths, padding and truncation. Compare token and sequence weighting. Establish adapter identity and checkpoint replay before comparing full and low-rank training.

See the [book plan](BOOK_PLAN.md), [section register](book/saim/section_data/section_status.csv), [migration notes](docs/IMPORT.md) and [C002 report](reports/C002/README.md).
